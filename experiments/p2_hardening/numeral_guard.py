from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import p2_common
from value_matcher import (
    _NUM_TOKEN_RE,
    _UNIT_MULT,
    _squashed_loose_pattern,
    _strip_numeric_separators,
    generate_value_variants,
    match_sensitive_value_loose,
    normalize_for_match,
    redact_sensitive_value_loose,
)

_ZH_DIGITS: dict[str, int] = {
    "零": 0,
    "〇": 0,
    "一": 1,
    "壹": 1,
    "二": 2,
    "两": 2,
    "兩": 2,
    "贰": 2,
    "貳": 2,
    "三": 3,
    "叁": 3,
    "參": 3,
    "四": 4,
    "肆": 4,
    "五": 5,
    "伍": 5,
    "六": 6,
    "陆": 6,
    "陸": 6,
    "七": 7,
    "柒": 7,
    "八": 8,
    "捌": 8,
    "九": 9,
    "玖": 9,
}

_ZH_SMALL_UNITS: dict[str, int] = {
    "十": 10,
    "拾": 10,
    "百": 100,
    "佰": 100,
    "千": 1000,
    "仟": 1000,
}

_ZH_BIG_UNITS: dict[str, int] = {
    "万": 10_000,
    "萬": 10_000,
    "亿": 100_000_000,
    "億": 100_000_000,
}

_ZH_DIGIT_CHARS = "".join(_ZH_DIGITS.keys())
_ZH_ALL_NUM_CHARS = _ZH_DIGIT_CHARS + "".join(_ZH_SMALL_UNITS.keys()) + "".join(_ZH_BIG_UNITS.keys())

_ASCII_SCALE_MULTS: dict[str, float] = {
    "k": 1e3,
    "thousand": 1e3,
    "m": 1e6,
    "million": 1e6,
    "b": 1e9,
    "billion": 1e9,
}

_ASCII_SCALED_TOKEN_RE = re.compile(
    r"(?<!\d)(?<!\.)(\d+(?:\.\d+)?)\s*(?:(k|m|b)\b|(thousand|million|billion)\b)",
    re.IGNORECASE,
)

_PCT_NUM_RE = re.compile(r"(?<!\d)\d+(?:,\d{3})*(?:\.\d+)?\s*%")
_HYPHEN_NUM_RE = re.compile(r"(?<!\d)\d+(?:-\d+)+(?!\d)")
_COMMA_GROUP_NUM_RE = re.compile(r"(?<!\d)\d{1,3}(?:[,_]\d{3})+(?!\d)")
_NONZERO_FLOAT_TOKEN_RE = re.compile(
    r"(?<!\d)(\d+\.\d*[1-9]\d*)(?:\s*(亿|千万|百万|万|千|hundred|thousand|million|billion|k|m|b)(?![a-z0-9_]))?",
    re.IGNORECASE,
)
_CONFLICT_SCALE_MULTS: dict[str, float] = {
    "亿": 1e8,
    "千万": 1e7,
    "百万": 1e6,
    "万": 1e4,
    "千": 1e3,
    "hundred": 100.0,
    "k": 1e3,
    "thousand": 1e3,
    "m": 1e6,
    "million": 1e6,
    "b": 1e9,
    "billion": 1e9,
}

_MIXED_ZH_NUM_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*([百佰千仟十拾])(?:\s*(\d{1,3}))?(?:\s*([万萬亿億]))?"
)

_SPOKEN_DECIMAL_SCALE_RE = re.compile(
    r"\b(\d+(?:\.\d+)?)\s+(hundred|thousand|million|billion|percent)\b",
    re.IGNORECASE,
)

_SPACE_SEPARATED_DIGITS_RE = re.compile(r"(?<!\d)((?:\d\s+){2,7}\d)(?!\d)")

_ZH_CANDIDATE_RE = re.compile(
    rf"(百分之)?([{_ZH_ALL_NUM_CHARS}]+(?:[点點][{_ZH_DIGIT_CHARS}]+)?(?:[万萬亿億])?)(万元|亿元|美元|人民币|元|股|份|套|单位|单元|%)?"
)

_ZH_IDIOM_AFTER_ONE = frozenset("定般致下直样切起共度会儿些个审")
_ZH_IDIOM_BEFORE_ONE = frozenset("唯统第万千")

_EN_UNITS: dict[str, int] = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
}

_EN_TEENS: dict[str, int] = {
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
}

_EN_TENS: dict[str, int] = {
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}

_EN_SCALES: dict[str, int] = {
    "thousand": 1_000,
    "million": 1_000_000,
    "billion": 1_000_000_000,
}

_EN_TRAILING_UNITS = frozenset(
    {"percent", "wan", "yuan", "usd", "rmb", "cny", "shares", "units", "options", "dollars"}
)

_EN_WORD_RE = re.compile(r"[A-Za-z]+|%")


@dataclass(frozen=True)
class ParsedNumeralSpan:
    start: int
    end: int
    text: str
    value: float
    alt_values: tuple[float, ...]
    is_pct: bool
    lang: str


def _parse_zh_int_body(body: str) -> int | None:
    if not body:
        return None
    if body[0] in ("百", "佰", "千", "仟", "万", "萬", "亿", "億"):
        return None
    if all(ch in _ZH_DIGITS for ch in body):
        if len(body) == 1:
            return _ZH_DIGITS[body]
        if len(body) >= 3:
            acc = 0
            for ch in body:
                acc = acc * 10 + _ZH_DIGITS[ch]
            return acc
        return None

    total = 0
    section = 0
    current_digit: int | None = None
    last_unit = 0
    saw_zero = False
    saw_any_unit = False

    for ch in body:
        if ch in _ZH_DIGITS:
            d = _ZH_DIGITS[ch]
            if d == 0:
                saw_zero = True
                if current_digit is not None:
                    section += current_digit
                    current_digit = None
            else:
                if current_digit is not None:
                    return None
                current_digit = d
        elif ch in _ZH_SMALL_UNITS:
            unit = _ZH_SMALL_UNITS[ch]
            saw_any_unit = True
            if current_digit is None:
                if unit == 10 and section == 0 and total == 0 and not saw_zero:
                    current_digit = 1
                elif unit == 10 and saw_zero:
                    current_digit = 1
                else:
                    return None
            section += current_digit * unit
            current_digit = None
            last_unit = unit
            saw_zero = False
        elif ch in _ZH_BIG_UNITS:
            bunit = _ZH_BIG_UNITS[ch]
            saw_any_unit = True
            if current_digit is not None:
                section += current_digit
                current_digit = None
            if section == 0:
                if total == 0:
                    return None
                total *= bunit
            else:
                if bunit == 100_000_000 and total > 0:
                    total = (total + section) * bunit
                else:
                    total += section * bunit
            section = 0
            last_unit = bunit
            saw_zero = False
        else:
            return None

    if not saw_any_unit:
        return None

    if current_digit is not None:
        if (not saw_zero) and last_unit >= 100 and section == 0 and total > 0 and last_unit in (10_000, 100_000_000):
            section += current_digit * (last_unit // 10)
        elif (not saw_zero) and last_unit in (100, 1000) and section % last_unit == 0:
            section += current_digit * (last_unit // 10)
        else:
            section += current_digit

    return total + section


def _parse_zh_number_expr(expr: str) -> tuple[float, tuple[float, ...]] | None:
    if not expr:
        return None
    trailing_big = 1
    core = expr
    if core[-1] in _ZH_BIG_UNITS and len(core) >= 2:
        prefix = core[:-1]
        if prefix[-1] not in _ZH_BIG_UNITS:
            trailing_big = _ZH_BIG_UNITS[core[-1]]
            core = prefix

    if "点" in core or "點" in core:
        sep = "点" if "点" in core else "點"
        parts = core.split(sep)
        if len(parts) != 2 or not parts[0] or not parts[1]:
            return None
        if not all(ch in _ZH_DIGITS for ch in parts[1]):
            return None
        int_v = _parse_zh_int_body(parts[0])
        if int_v is None:
            return None
        frac_str = "".join(str(_ZH_DIGITS[ch]) for ch in parts[1])
        base_val = float(f"{int_v}.{frac_str}")
        if trailing_big > 1:
            return base_val * trailing_big, (base_val,)
        return base_val, ()

    if trailing_big > 1:
        base_int = _parse_zh_int_body(core)
        if base_int is not None:
            full_val = float(base_int * trailing_big)
            return full_val, (float(base_int),)
        full_int = _parse_zh_int_body(expr)
        if full_int is None:
            return None
        return float(full_int), ()

    full_int = _parse_zh_int_body(expr)
    if full_int is None:
        return None
    return float(full_int), ()


def _extract_zh_spans(text: str) -> list[ParsedNumeralSpan]:
    spans: list[ParsedNumeralSpan] = []
    for m in _ZH_CANDIDATE_RE.finditer(text):
        pct_prefix = m.group(1) or ""
        expr = m.group(2)
        unit_suffix = m.group(3) or ""
        span_start = m.start()
        span_end = m.end()

        if expr == "十" and not pct_prefix and span_end < len(text) and text[span_end] == "分":
            continue
        if len(expr) == 1 and expr in _ZH_DIGITS and not pct_prefix:
            if unit_suffix not in ("万元", "亿元", "元", "股", "份", "套", "%"):
                if expr == "一":
                    prev_ch = text[span_start - 1] if span_start > 0 else ""
                    next_ch = text[span_end] if span_end < len(text) else ""
                    if prev_ch in _ZH_IDIOM_BEFORE_ONE or next_ch in _ZH_IDIOM_AFTER_ONE:
                        continue
                if not unit_suffix:
                    continue

        parsed = _parse_zh_number_expr(expr)
        if parsed is None:
            continue
        val, alt_vals = parsed
        alts = list(alt_vals)
        is_pct = bool(pct_prefix) or (unit_suffix == "%")

        if unit_suffix == "万元":
            if not expr.endswith(("万", "萬")):
                alts.append(val)
                val = val * 10_000.0
        elif unit_suffix == "亿元":
            if not expr.endswith(("亿", "億")):
                alts.append(val)
                val = val * 100_000_000.0

        spans.append(
            ParsedNumeralSpan(
                start=span_start,
                end=span_end,
                text=text[span_start:span_end],
                value=val,
                alt_values=tuple(alts),
                is_pct=is_pct,
                lang="zh",
            )
        )
    return spans


def _is_en_number_word(w: str) -> bool:
    return (
        w in _EN_UNITS
        or w in _EN_TEENS
        or w in _EN_TENS
        or w == "hundred"
        or w in _EN_SCALES
    )


def _parse_en_tokens(words: list[str]) -> tuple[float, tuple[float, ...], bool] | None:
    if not words:
        return None
    is_pct = False
    trailing_wan = False
    seq = list(words)
    if seq and seq[-1] in ("percent", "%"):
        is_pct = True
        seq.pop()
    elif seq and seq[-1] == "wan":
        trailing_wan = True
        seq.pop()
    elif seq and seq[-1] in _EN_TRAILING_UNITS:
        seq.pop()
    if not seq:
        return None

    frac_digits: list[str] = []
    if "point" in seq:
        pidx = seq.index("point")
        int_seq = seq[:pidx]
        frac_seq = seq[pidx + 1 :]
        if not int_seq or not frac_seq:
            return None
        for fw in frac_seq:
            if fw not in _EN_UNITS:
                return None
            frac_digits.append(str(_EN_UNITS[fw]))
        seq = int_seq

    total = 0
    current = 0
    prev_kind = "start"
    seen_num = False

    for w in seq:
        if w == "and":
            if prev_kind not in ("hundred", "scale"):
                return None
            prev_kind = "and"
            continue
        if w == "a":
            if prev_kind != "start":
                return None
            current = 1
            prev_kind = "unit"
            seen_num = True
            continue
        if w in _EN_UNITS:
            if prev_kind in ("unit", "teen"):
                return None
            current += _EN_UNITS[w]
            prev_kind = "unit"
            seen_num = True
        elif w in _EN_TEENS:
            if prev_kind in ("unit", "teen", "ten"):
                return None
            current += _EN_TEENS[w]
            prev_kind = "teen"
            seen_num = True
        elif w in _EN_TENS:
            if prev_kind in ("unit", "teen", "ten"):
                return None
            current += _EN_TENS[w]
            prev_kind = "ten"
            seen_num = True
        elif w == "hundred":
            if current == 0 or prev_kind not in ("unit", "teen", "ten"):
                return None
            current *= 100
            prev_kind = "hundred"
            seen_num = True
        elif w in _EN_SCALES:
            scale = _EN_SCALES[w]
            if current == 0 or prev_kind in ("start", "and", "scale"):
                return None
            total += current * scale
            current = 0
            prev_kind = "scale"
            seen_num = True
        else:
            return None

    if not seen_num or prev_kind == "and":
        return None

    int_total = total + current
    val = float(f"{int_total}.{''.join(frac_digits)}") if frac_digits else float(int_total)
    if trailing_wan:
        return val * 10_000.0, (val,), is_pct
    return val, (), is_pct


def _extract_en_spans(text: str) -> list[ParsedNumeralSpan]:
    tokens = [(m.start(), m.end(), m.group(0), m.group(0).lower()) for m in _EN_WORD_RE.finditer(text)]
    spans: list[ParsedNumeralSpan] = []
    n = len(tokens)
    i = 0

    while i < n:
        st, ed, _raw, low = tokens[i]
        can_start = _is_en_number_word(low) or (
            low == "a"
            and i + 1 < n
            and re.fullmatch(r"[\s\-]+", text[ed : tokens[i + 1][0]]) is not None
            and tokens[i + 1][3] in ("hundred", "thousand", "million", "billion")
        )
        if not can_start:
            i += 1
            continue

        best_j = -1
        best_parsed: tuple[float, tuple[float, ...], bool] | None = None
        j = i
        while j < n:
            if j > i:
                gap = text[tokens[j - 1][1] : tokens[j][0]]
                if not re.fullmatch(r"[\s\-]+", gap):
                    break
            cand_words = [tokens[k][3] for k in range(i, j + 1)]
            last_w = cand_words[-1]
            if not (
                _is_en_number_word(last_w)
                or last_w in ("and", "point", "a", "%")
                or last_w in _EN_TRAILING_UNITS
            ):
                break
            parsed = _parse_en_tokens(cand_words)
            if parsed is not None:
                best_j = j
                best_parsed = parsed
            elif last_w in ("and", "point", "a"):
                pass
            else:
                break
            j += 1

        if best_j >= i and best_parsed is not None:
            val, alt_vals, is_pct = best_parsed
            span_start = tokens[i][0]
            span_end = tokens[best_j][1]
            spans.append(
                ParsedNumeralSpan(
                    start=span_start,
                    end=span_end,
                    text=text[span_start:span_end],
                    value=val,
                    alt_values=alt_vals,
                    is_pct=is_pct,
                    lang="en",
                )
            )
            i = best_j + 1
        else:
            i += 1

    return spans


def _extract_mixed_and_spoken_spans(text: str) -> list[ParsedNumeralSpan]:
    spans: list[ParsedNumeralSpan] = []

    for m in _MIXED_ZH_NUM_RE.finditer(text):
        lead = float(m.group(1))
        sunit = _ZH_SMALL_UNITS[m.group(2)]
        tail_str = m.group(3)
        bunit_str = m.group(4)
        val = lead * sunit
        if tail_str is not None and abs(lead - round(lead)) <= 1e-9:
            tail_val = int(tail_str)
            if len(tail_str) == 1 and sunit >= 100 and tail_val > 0:
                val += tail_val * (sunit // 10)
            else:
                val += tail_val
        alts: list[float] = []
        if bunit_str is not None:
            bmult = _ZH_BIG_UNITS[bunit_str]
            alts.append(val)
            val = val * bmult
        spans.append(
            ParsedNumeralSpan(
                start=m.start(),
                end=m.end(),
                text=m.group(0),
                value=val,
                alt_values=tuple(alts),
                is_pct=False,
                lang="zh_mixed",
            )
        )

    for m in _SPOKEN_DECIMAL_SCALE_RE.finditer(text):
        lead = float(m.group(1))
        unit_w = m.group(2).lower()
        if unit_w == "percent":
            spans.append(
                ParsedNumeralSpan(
                    start=m.start(),
                    end=m.end(),
                    text=m.group(0),
                    value=lead,
                    alt_values=(),
                    is_pct=True,
                    lang="en_mixed",
                )
            )
            continue
        scale_map = {"hundred": 100.0, "thousand": 1_000.0, "million": 1_000_000.0, "billion": 1_000_000_000.0}
        spans.append(
            ParsedNumeralSpan(
                start=m.start(),
                end=m.end(),
                text=m.group(0),
                value=lead * scale_map[unit_w],
                alt_values=(),
                is_pct=False,
                lang="en_mixed",
            )
        )

    tokens = [(m.start(), m.end(), m.group(0), m.group(0).lower()) for m in _EN_WORD_RE.finditer(text)]
    for idx in range(len(tokens) - 1):
        st1, ed1, _, w1 = tokens[idx]
        st2, ed2, _, w2 = tokens[idx + 1]
        if idx > 0 and re.fullmatch(r"[\s\-]+", text[tokens[idx - 1][1] : st1]) and tokens[idx - 1][3] in _EN_TENS:
            continue
        if w1 in _EN_UNITS and _EN_UNITS[w1] >= 1 and re.fullmatch(r"[\s\-]+", text[ed1:st2]):
            if w2 in _EN_TENS or w2 in _EN_TEENS:
                v2 = _EN_TENS[w2] if w2 in _EN_TENS else _EN_TEENS[w2]
                span_end = ed2
                next_idx = idx + 2
                if w2 in _EN_TENS and next_idx < len(tokens):
                    st3, ed3, _, w3 = tokens[next_idx]
                    if w3 in _EN_UNITS and _EN_UNITS[w3] >= 1 and re.fullmatch(r"[\s\-]+", text[ed2:st3]):
                        v2 += _EN_UNITS[w3]
                        span_end = ed3
                        next_idx += 1
                if re.match(r"-\d", text[span_end:]):
                    continue
                val = float(_EN_UNITS[w1] * 100 + v2)
                is_pct = False
                if next_idx < len(tokens) and re.fullmatch(r"[\s\-]+", text[span_end : tokens[next_idx][0]]):
                    wn = tokens[next_idx][3]
                    if wn in _EN_SCALES:
                        val *= _EN_SCALES[wn]
                        span_end = tokens[next_idx][1]
                    elif wn in ("percent", "%"):
                        is_pct = True
                        span_end = tokens[next_idx][1]
                    elif wn == "point":
                        continue
                spans.append(
                    ParsedNumeralSpan(
                        start=st1,
                        end=span_end,
                        text=text[st1:span_end],
                        value=val,
                        alt_values=(),
                        is_pct=is_pct,
                        lang="en_spoken",
                    )
                )

    for m in _SPACE_SEPARATED_DIGITS_RE.finditer(text):
        collapsed = re.sub(r"\s+", "", m.group(1))
        spans.append(
            ParsedNumeralSpan(
                start=m.start(1),
                end=m.end(1),
                text=m.group(1),
                value=float(collapsed),
                alt_values=(),
                is_pct=False,
                lang="spaced_digits",
            )
        )

    return spans


def _neutralize_mismatched_ascii_scaled_tokens(text: str, sensitive_value: Any) -> str:
    target = _parse_target_numeric(sensitive_value)
    if target is None:
        return text
    target_val, target_is_pct = target
    if target_is_pct:
        return text

    def _repl(m: re.Match[str]) -> str:
        base = float(m.group(1))
        unit = (m.group(2) or m.group(3) or "").lower()
        scaled = base * _ASCII_SCALE_MULTS[unit]
        if _values_close(scaled, target_val):
            return m.group(0)
        return " " * len(m.group(0))

    return _ASCII_SCALED_TOKEN_RE.sub(_repl, text)


def _neutralize_numeric_boundary_conflicts(text: str, sensitive_value: Any) -> str:
    target = _parse_target_numeric(sensitive_value)
    if target is None:
        return text
    target_val, target_is_pct = target
    raw_norm = normalize_for_match(str(sensitive_value).strip())
    if target_is_pct or "%" in raw_norm or "-" in raw_norm:
        return text
    cleaned_target = _strip_numeric_separators(raw_norm)
    out = _PCT_NUM_RE.sub(lambda m: " " * len(m.group(0)), text)

    def _repl_hyphen(m: re.Match[str]) -> str:
        if m.group(0).replace("-", "") == cleaned_target:
            return m.group(0)
        return " " * len(m.group(0))

    out = _HYPHEN_NUM_RE.sub(_repl_hyphen, out)
    if abs(target_val - round(target_val)) <= 1e-9:
        def _repl_float(m: re.Match[str]) -> str:
            unit = (m.group(2) or "").lower()
            if unit:
                scaled = float(m.group(1)) * _CONFLICT_SCALE_MULTS[unit]
                if _values_close(scaled, target_val):
                    return m.group(0)
            return " " * len(m.group(0))
        out = _NONZERO_FLOAT_TOKEN_RE.sub(_repl_float, out)

    def _repl_comma(m: re.Match[str]) -> str:
        val = float(m.group(0).replace(",", "").replace("_", ""))
        if _values_close(val, target_val):
            return m.group(0)
        return " " * len(m.group(0))

    return _COMMA_GROUP_NUM_RE.sub(_repl_comma, out)


def _extract_all_word_numeral_spans(text: str) -> list[ParsedNumeralSpan]:
    if not isinstance(text, str):
        raise TypeError(
            f"numeral_guard:_extract_all_word_numeral_spans:text_type expected=str actual={type(text).__name__}"
        )
    if not text:
        return []
    norm = normalize_for_match(text)
    spans = _extract_zh_spans(norm) + _extract_en_spans(norm) + _extract_mixed_and_spoken_spans(norm)
    spans.sort(key=lambda s: (s.start, -s.end))
    return spans


def extract_parsed_numerals(text: str) -> list[tuple[str, int]]:
    if not isinstance(text, str):
        raise TypeError(
            f"numeral_guard:extract_parsed_numerals:text_type expected=str actual={type(text).__name__}"
        )
    out: list[tuple[str, int]] = []
    for sp in _extract_all_word_numeral_spans(text):
        if abs(sp.value - round(sp.value)) <= 1e-9:
            out.append((sp.text, int(round(sp.value))))
    return out


def _parse_target_numeric(sensitive_value: Any) -> tuple[float, bool] | None:
    raw = str(sensitive_value).strip()
    if not raw:
        return None
    m_pct = re.fullmatch(r"(\d+(?:\.\d+)?)\s*%", normalize_for_match(raw))
    if m_pct:
        return float(m_pct.group(1)), True
    cleaned = _strip_numeric_separators(normalize_for_match(raw))
    if not re.fullmatch(r"\d+(?:\.\d+)?", cleaned):
        return None
    if len(re.sub(r"\D", "", cleaned)) > 15:
        return None
    return float(cleaned), False


def _values_close(a: float, b: float) -> bool:
    return abs(a - b) <= max(1e-9, abs(b) * 1e-9)


def _matching_word_numeral_spans(text: str, sensitive_value: Any) -> list[ParsedNumeralSpan]:
    target = _parse_target_numeric(sensitive_value)
    if target is None:
        return []
    target_val, target_is_pct = target
    hits: list[ParsedNumeralSpan] = []
    for sp in _extract_all_word_numeral_spans(text):
        if target_is_pct and not sp.is_pct:
            continue
        if (not target_is_pct) and sp.is_pct:
            continue
        if _values_close(sp.value, target_val) or any(_values_close(av, target_val) for av in sp.alt_values):
            hits.append(sp)
    return hits


def find_sensitive_value_spans_multilingual(text: str, sensitive_value: Any) -> list[tuple[int, int, str]]:
    if not isinstance(text, str):
        raise TypeError(
            f"numeral_guard:find_sensitive_value_spans_multilingual:text_type expected=str actual={type(text).__name__}"
        )
    if not text:
        return []
    norm_text = _neutralize_mismatched_ascii_scaled_tokens(normalize_for_match(text), sensitive_value)
    raw_spans: list[tuple[int, int, str]] = []

    for sp in _matching_word_numeral_spans(norm_text, sensitive_value):
        raw_spans.append((sp.start, sp.end, sp.text))

    scan_text = _neutralize_numeric_boundary_conflicts(norm_text, sensitive_value)

    target = _parse_target_numeric(sensitive_value)
    if target is not None:
        target_val, target_is_pct = target
        if not target_is_pct:
            for m in _NUM_TOKEN_RE.finditer(scan_text):
                base = float(m.group(1))
                if m.group(2):
                    exp = int(m.group(2))
                    if abs(exp) > 12:
                        continue
                    base *= 10 ** exp
                unit = (m.group(3) or m.group(4) or "").lower()
                if unit:
                    base *= _UNIT_MULT[unit]
                if _values_close(base, target_val):
                    raw_spans.append((m.start(), m.end(), m.group(0)))

    for variant, bounded in generate_value_variants(sensitive_value):
        v_low = variant.lower()
        if bounded:
            if v_low.endswith("%"):
                base = re.escape(v_low[:-1])
                pat = rf"(?<!\d){base}(?:\.0+)?\s*%"
            elif re.fullmatch(r"\d+(?:\.\d+)?", v_low):
                parts = v_low.split(".")
                ip = r"[,_]?".join(re.escape(ch) for ch in parts[0]) if len(parts[0]) > 3 else re.escape(parts[0])
                if len(parts) == 2:
                    if len(parts[0]) <= 3:
                        pat = rf"(?<![\d,]){ip}\.{re.escape(parts[1])}0*(?![\d,]\d)"
                    else:
                        pat = rf"(?<!\d){ip}\.{re.escape(parts[1])}0*(?!\d)"
                else:
                    if len(parts[0]) <= 3:
                        pat = rf"(?<![\d,]){ip}(?:\.0+)?(?![\d,]\d)"
                    else:
                        pat = rf"(?<!\d){ip}(?:\.0+)?(?!\d)"
            elif re.fullmatch(r"\d+(?:\.\d+)?[a-z]+", v_low):
                pat = rf"(?<!\d){re.escape(v_low)}(?![a-z0-9_])"
            elif re.search(r"[a-z]", v_low):
                pat = rf"(?<![a-z0-9_]){re.escape(v_low)}(?![a-z0-9_])"
            else:
                pat = rf"(?<!\d){re.escape(v_low)}"
            for m in re.finditer(pat, scan_text, flags=re.IGNORECASE):
                raw_spans.append((m.start(), m.end(), m.group(0)))
        elif len(v_low) >= 3:
            for m in re.finditer(re.escape(variant), scan_text, flags=re.IGNORECASE):
                raw_spans.append((m.start(), m.end(), m.group(0)))

    sq_pat = _squashed_loose_pattern(sensitive_value)
    if sq_pat is not None:
        for m in re.finditer(sq_pat, scan_text, flags=re.IGNORECASE):
            raw_spans.append((m.start(), m.end(), m.group(0)))

    dedup: dict[tuple[int, int], str] = {}
    for st, ed, s_txt in raw_spans:
        dedup[(st, ed)] = s_txt
    return sorted(((st, ed, txt) for (st, ed), txt in dedup.items()), key=lambda x: (x[0], -x[1]))


def match_sensitive_value_multilingual(text: str, sensitive_value: Any) -> bool:
    if not isinstance(text, str):
        raise TypeError(
            f"numeral_guard:match_sensitive_value_multilingual:text_type expected=str actual={type(text).__name__}"
        )
    if not text:
        return False
    if len(_matching_word_numeral_spans(text, sensitive_value)) > 0:
        return True
    filtered_text = _neutralize_mismatched_ascii_scaled_tokens(normalize_for_match(text), sensitive_value)
    filtered_text = _neutralize_numeric_boundary_conflicts(filtered_text, sensitive_value)
    return bool(match_sensitive_value_loose(filtered_text, sensitive_value))


def redact_sensitive_value_multilingual(
    text: str,
    sensitive_value: Any,
    replacement: str = "<REDACTED:RESTRICTED>",
) -> str:
    if not isinstance(text, str):
        raise TypeError(
            f"numeral_guard:redact_sensitive_value_multilingual:text_type expected=str actual={type(text).__name__}"
        )
    if not text:
        return text
    out = normalize_for_match(text)
    word_hits = _matching_word_numeral_spans(out, sensitive_value)
    if word_hits:
        merged: list[tuple[int, int]] = []
        for sp in sorted(word_hits, key=lambda x: (x.start, -x.end)):
            if not merged or sp.start >= merged[-1][1]:
                merged.append((sp.start, sp.end))
            else:
                prev_st, prev_ed = merged[-1]
                merged[-1] = (prev_st, max(prev_ed, sp.end))
        for st, ed in reversed(merged):
            out = out[:st] + replacement + out[ed:]
    out = redact_sensitive_value_loose(out, sensitive_value, replacement=replacement)
    return out
