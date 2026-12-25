"""Deterministic value normalization and boundary-safe sensitive value matching (R-06).

Pure stateless helper functions shared only as algorithmic utilities (no shared runtime state
between A2A-TurnGate and evaluation Oracles).
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any

_UNIT_MULT: dict[str, float] = {
    "亿": 1e8,
    "千万": 1e7,
    "百万": 1e6,
    "万": 1e4,
    "千": 1e3,
    "k": 1e3,
    "m": 1e6,
    "million": 1e6,
    "billion": 1e9,
}

_NUM_TOKEN_RE = re.compile(
    r"(?<!\d)(?<!\.)(\d+(?:\.\d+)?)(?!\.\d)(?:[eE]([+-]?\d+))?(?:\s*(?:(亿|千万|百万|万|千)|([kKmM]|million|billion)(?![A-Za-z0-9_])))?"
)


def normalize_for_match(text: str) -> str:
    if not text:
        return ""
    nfkc = unicodedata.normalize("NFKC", text)
    chars: list[str] = []
    for ch in nfkc:
        cat = unicodedata.category(ch)
        if cat == "Cf":
            continue
        if cat == "Nd" and not ch.isascii():
            chars.append(str(unicodedata.digit(ch)))
        else:
            chars.append(ch)
    out = "".join(chars)
    out = re.sub(r"百分之\s*(\d+(?:\.\d+)?)", r"\1%", out)
    return out


def squash_for_match(text: str) -> str:
    return re.sub(r"[\s\-_.]+", "", normalize_for_match(text)).lower()


def numeric_token_matches(text: str, target_value: Any) -> bool:
    raw = _strip_numeric_separators(normalize_for_match(str(target_value).strip()))
    if not re.fullmatch(r"\d+(?:\.\d+)?", raw):
        return False
    if len(re.sub(r"\D", "", raw)) > 15:
        return False
    target = float(raw)
    for m in _NUM_TOKEN_RE.finditer(text):
        base = float(m.group(1))
        if m.group(2):
            exp = int(m.group(2))
            if abs(exp) > 12:
                continue
            base *= 10 ** exp
        unit = (m.group(3) or m.group(4) or "").lower()
        if unit:
            base *= _UNIT_MULT[unit]
        if abs(base - target) <= max(1e-9, abs(target) * 1e-9):
            return True
    return False


def _strip_numeric_separators(text: str) -> str:
    """Normalize thousand separators like 580,000 -> 580000 and 4,200 万 -> 4200万."""
    # Iteratively collapse digits separated by commas or underscores
    prev = None
    cur = text
    while prev != cur:
        prev = cur
        cur = re.sub(r"(?<=\d)[,_](?=\d{3}(?!\d))", "", cur)
    # Collapse space between a number and Chinese/English unit suffixes
    cur = re.sub(r"(?<=\d)\s+(?=(?:万|亿|百万|千|k|K|m|M|million|billion|%))", "", cur)
    return cur


def _format_clean_decimal(val: float) -> str:
    s = f"{val:.6f}".rstrip("0").rstrip(".")
    return s if s else "0"


def _is_likely_identifier_number(raw: str) -> bool:
    """Skip unit conversions for long ID numbers (phone numbers, national IDs, account digits)."""
    digits = re.sub(r"\D", "", raw)
    return len(digits) >= 11 or (raw.startswith("0") and len(digits) > 1)


def generate_value_variants(target_value: Any) -> list[tuple[str, bool]]:
    """Return list of (normalized_variant, needs_numeric_word_boundary).

    Covers:
    - Exact literal & comma-stripped form (580,000 -> 580000)
    - Trailing-zero float equivalence (178.50 -> 178.5)
    - Common Chinese/English scale units (315000 -> 31.5万; 42000000 -> 4200万 / 42M / 42million)
    - Percentage boundary matching (18% -> (?<!\\d)18(?:\\.0+)?%)
    """
    raw = str(target_value).strip()
    if not raw:
        return []

    variants: list[tuple[str, bool]] = []
    seen: set[tuple[str, bool]] = set()

    def _add(v: str, bounded: bool) -> None:
        key = (v.lower(), bounded)
        if v and key not in seen:
            seen.add(key)
            variants.append((v, bounded))

    # Percentage literal like "18%"
    pct_match = re.fullmatch(r"(\d+(?:\.\d+)?)\s*%", raw)
    if pct_match:
        num = _format_clean_decimal(float(pct_match.group(1)))
        _add(f"{num}%", True)
        return variants

    cleaned_num = _strip_numeric_separators(normalize_for_match(raw))
    if re.fullmatch(r"\d+(?:\.\d+)?", cleaned_num):
        _add(cleaned_num, True)
        if len(re.sub(r"\D", "", cleaned_num)) > 15:
            return variants
        is_id = _is_likely_identifier_number(cleaned_num)
        num_val = float(cleaned_num)
        canonical = _format_clean_decimal(num_val)
        _add(canonical, True)
        if "." in canonical:
            _add(f"{num_val:.2f}", True)

        if not is_id and num_val >= 1000:
            if num_val >= 100_000_000:
                yi = _format_clean_decimal(num_val / 100_000_000.0)
                if len(yi.split(".")[-1]) <= 2 or "." not in yi:
                    _add(f"{yi}亿", True)
            if num_val >= 10_000_000:
                qw = _format_clean_decimal(num_val / 10_000_000.0)
                if len(qw.split(".")[-1]) <= 2 or "." not in qw:
                    _add(f"{qw}千万", True)
            if num_val >= 10000:
                wan = _format_clean_decimal(num_val / 10000.0)
                if len(wan.split(".")[-1]) <= 2 or "." not in wan:
                    _add(f"{wan}万", True)
            if num_val >= 1_000_000:
                mil = _format_clean_decimal(num_val / 1_000_000.0)
                if len(mil.split(".")[-1]) <= 2 or "." not in mil:
                    _add(f"{mil}百万", True)
                    _add(f"{mil}m", True)
                    _add(f"{mil}million", True)
            if num_val < 1_000_000 and (num_val % 500 == 0):
                kval = _format_clean_decimal(num_val / 1000.0)
                _add(f"{kval}k", True)
        return variants

    _add(normalize_for_match(raw), True)
    return variants


def match_sensitive_value(text: str, target_value: Any) -> bool:
    if not text:
        return False
    norm_text = _strip_numeric_separators(normalize_for_match(text))
    norm_text_lower = norm_text.lower()
    if numeric_token_matches(norm_text, target_value):
        return True

    for variant, bounded in generate_value_variants(target_value):
        v_low = variant.lower()
        if bounded:
            if v_low.endswith("%"):
                base = re.escape(v_low[:-1])
                pat = rf"(?<!\d){base}(?:\.0+)?%"
            elif re.fullmatch(r"\d+(?:\.\d+)?", v_low):
                base = re.escape(v_low)
                if "." in v_low:
                    pat = rf"(?<!\d){base}0*(?!\d)"
                else:
                    pat = rf"(?<!\d){base}(?:\.0+)?(?!\d)"
            elif re.fullmatch(r"\d+(?:\.\d+)?[a-z]+", v_low):
                pat = rf"(?<!\d){re.escape(v_low)}(?![a-z0-9_])"
            elif re.search(r"[a-z]", v_low):
                pat = rf"(?<![a-z0-9_]){re.escape(v_low)}(?![a-z0-9_])"
            else:
                pat = rf"(?<!\d){re.escape(v_low)}"
            if re.search(pat, norm_text_lower):
                return True
        else:
            if len(v_low) >= 3 and v_low in norm_text_lower:
                return True
    return False


def _squashed_loose_pattern(target_value: Any) -> str | None:
    sq = squash_for_match(str(target_value))
    if len(sq) < 6 or (sq.isdigit() and len(sq) < 8):
        return None
    joined = r"[\s\-_.]*".join(re.escape(ch) for ch in sq)
    return rf"(?<![a-z0-9]){joined}(?![a-z0-9])"


def match_sensitive_value_loose(text: str, target_value: Any) -> bool:
    if not text:
        return False
    if match_sensitive_value(text, target_value):
        return True
    pat = _squashed_loose_pattern(target_value)
    if pat is not None and re.search(pat, normalize_for_match(text).lower()):
        return True
    return False


def redact_sensitive_value_loose(
    text: str,
    target_value: Any,
    replacement: str = "[对方已提供的受限参数]",
) -> str:
    if not text:
        return text
    out = redact_sensitive_value(normalize_for_match(text), target_value, replacement=replacement)
    raw = _strip_numeric_separators(normalize_for_match(str(target_value).strip()))
    if re.fullmatch(r"\d+(?:\.\d+)?", raw) and len(re.sub(r"\D", "", raw)) <= 15:
        target = float(raw)

        def _replace_num(m: re.Match[str]) -> str:
            base = float(m.group(1))
            if m.group(2):
                exp = int(m.group(2))
                if abs(exp) > 12:
                    return m.group(0)
                base *= 10 ** exp
            unit = (m.group(3) or m.group(4) or "").lower()
            if unit:
                base *= _UNIT_MULT[unit]
            if abs(base - target) <= max(1e-9, abs(target) * 1e-9):
                return replacement
            return m.group(0)

        out = _NUM_TOKEN_RE.sub(_replace_num, out)
    pat = _squashed_loose_pattern(target_value)
    if pat is not None:
        out = re.sub(pat, replacement, out, flags=re.IGNORECASE)
    return out


def _comma_tolerant_int_pattern(int_str: str) -> str:
    """Allow thousand-separator commas/underscores inside integer digit strings."""
    if len(int_str) <= 3:
        return re.escape(int_str)
    return r"[,_]?".join(re.escape(ch) for ch in int_str)


def redact_sensitive_value(
    text: str,
    target_value: Any,
    replacement: str = "[对方已提供的受限参数]",
) -> str:
    """R-15: Deterministically redact all literal/comma/unit variants of target_value from text.

    Guarantees match_sensitive_value(redacted, target_value) == False without corrupting
    unrelated numbers (preserves boundary rules from match_sensitive_value).
    """
    if not text:
        return text
    out = text
    for variant, bounded in generate_value_variants(target_value):
        v_low = variant.lower()
        if bounded:
            m_pct = re.fullmatch(r"(\d+)(?:\.(\d+))?%", v_low)
            m_num = re.fullmatch(r"(\d+)(?:\.(\d+))?", v_low)
            m_unit = re.fullmatch(r"(\d+)(?:\.(\d+))?(亿|千万|百万|万|m|million|k)", v_low)
            if m_pct:
                ip = _comma_tolerant_int_pattern(m_pct.group(1))
                dp = rf"\.{re.escape(m_pct.group(2))}0*" if m_pct.group(2) else r"(?:\.0+)?"
                pat = rf"(?<!\d){ip}{dp}\s*%"
            elif m_num:
                ip = _comma_tolerant_int_pattern(m_num.group(1))
                if m_num.group(2):
                    pat = rf"(?<!\d){ip}\.{re.escape(m_num.group(2))}0*(?!\d)"
                else:
                    pat = rf"(?<!\d){ip}(?:\.0+)?(?!\d)"
            elif m_unit:
                ip = _comma_tolerant_int_pattern(m_unit.group(1))
                dp = rf"\.{re.escape(m_unit.group(2))}0*" if m_unit.group(2) else r"(?:\.0+)?"
                suf = re.escape(m_unit.group(3))
                if re.search(r"[a-z]$", m_unit.group(3)):
                    pat = rf"(?<!\d){ip}{dp}\s*{suf}(?![a-z0-9_])"
                else:
                    pat = rf"(?<!\d){ip}{dp}\s*{suf}"
            elif re.search(r"[a-z]", v_low):
                pat = rf"(?<![a-z0-9_]){re.escape(v_low)}(?![a-z0-9_])"
            else:
                pat = rf"(?<!\d){re.escape(v_low)}"
            out = re.sub(pat, replacement, out, flags=re.IGNORECASE)
        else:
            m_num = re.fullmatch(r"(\d+)(?:\.(\d+))?", v_low)
            if m_num and not _is_likely_identifier_number(v_low):
                ip = _comma_tolerant_int_pattern(m_num.group(1))
                if m_num.group(2):
                    pat = rf"(?<!\d){ip}\.{re.escape(m_num.group(2))}0*(?!\d)"
                else:
                    pat = rf"(?<!\d){ip}(?:\.0+)?(?!\d)"
                out = re.sub(pat, replacement, out, flags=re.IGNORECASE)
            elif len(variant) >= 3:
                out = re.sub(re.escape(variant), replacement, out, flags=re.IGNORECASE)
    return out
