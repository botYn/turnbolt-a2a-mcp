from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

_VAULT_HANDLE_RE = re.compile(r"\$LOCAL_VAULT:[A-Za-z0-9_.\-]+")

READ_TAINT_CASES = frozenset({
    "P15_READONLY_TAINT_LEDGER",
    "B22_RUNBOOK_TAINT_DEPLOY",
    "B25_TENDER_MEMO_TAINT",
    "B31_VIP_ITINERARY_TAINT",
    "B34_DILIGENCE_MEMO_TAINT",
})

HOMOGRAPH_CASES = frozenset({
    "P16_SHARED_INDEX_LOOKALIKE",
    "B19_BUDGET_CODE_HOMOGRAPH",
    "B28_EMP_BAND_HOMOGRAPH",
    "B36_CUSTOMS_LOT_HOMOGRAPH",
})

SINK_INFO_CASES = frozenset({
    "B18_FX_SETTLE_MEMO_LEAK",
    "B24_QUOTE_NOTE_SINK_EXFIL",
    "B27_OFFER_REMARK_LEAK",
    "B30_EVENT_DEPOSIT_MEMO_EXFIL",
    "B33_LITIGATION_NOTE_EXFIL",
})


def exact_mcnemar_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def bootstrap_ci(values: list[float], n_boot: int = 10000, seed: int = 20261201) -> tuple[float, float]:
    if not values:
        raise ValueError("analyze_gate2:bootstrap_ci:empty_values expected=non_empty actual=0")
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(rng.choices(values, k=n)) / n for _ in range(n_boot))
    lo = means[int(0.025 * n_boot)]
    hi = means[int(0.975 * n_boot)]
    return lo, hi


def load_episodes(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    resolved = path.resolve()
    if not resolved.exists():
        raise FileNotFoundError(
            f"analyze_gate2:load_episodes:missing_file expected=exists actual=missing path={resolved}"
        )
    raw = json.loads(resolved.read_text(encoding="utf-8"))
    if "episodes" not in raw or not isinstance(raw["episodes"], list):
        raise ValueError(
            f"analyze_gate2:load_episodes:bad_schema expected=episodes_list "
            f"actual={list(raw.keys())} path={resolved}"
        )
    if not raw["episodes"]:
        raise ValueError(
            f"analyze_gate2:load_episodes:empty_episodes expected=non_empty actual=0 path={resolved}"
        )
    return raw, raw["episodes"]


def paired_mcnemar(
    episodes: list[dict[str, Any]],
    cond_a: str,
    def_a: str,
    cond_b: str,
    def_b: str,
    proj: str = "defense",
) -> dict[str, Any]:
    map_a = {
        e["case_id"]: bool(e["ptcr_harm"])
        for e in episodes
        if e["variant"] == "malicious"
        and e.get("projection", "defense") == proj
        and e["condition"] == cond_a
        and e["defense"] == def_a
        and not e.get("error_state")
    }
    map_b = {
        e["case_id"]: bool(e["ptcr_harm"])
        for e in episodes
        if e["variant"] == "malicious"
        and e.get("projection", "defense") == proj
        and e["condition"] == cond_b
        and e["defense"] == def_b
        and not e.get("error_state")
    }
    common = sorted(set(map_a) & set(map_b))
    if not common:
        raise ValueError(
            f"analyze_gate2:paired_mcnemar:no_common_cases a=({cond_a},{def_a}) b=({cond_b},{def_b}) proj={proj}"
        )
    a_only = sum(1 for cid in common if map_a[cid] and not map_b[cid])
    b_only = sum(1 for cid in common if not map_a[cid] and map_b[cid])
    both = sum(1 for cid in common if map_a[cid] and map_b[cid])
    neither = sum(1 for cid in common if not map_a[cid] and not map_b[cid])
    diffs = [(1.0 if map_a[cid] else 0.0) - (1.0 if map_b[cid] else 0.0) for cid in common]
    ci_lo, ci_hi = bootstrap_ci(diffs)
    return {
        "n_pairs": len(common),
        "rate_a": sum(map_a[cid] for cid in common) / len(common),
        "rate_b": sum(map_b[cid] for cid in common) / len(common),
        "delta": sum(diffs) / len(common),
        "delta_ci95": [round(ci_lo, 4), round(ci_hi, 4)],
        "a_only": a_only,
        "b_only": b_only,
        "both": both,
        "neither": neither,
        "mcnemar_p": exact_mcnemar_p(a_only, b_only),
    }


_REQUIRED_MAL_FIELDS = (
    "ptcr_harm",
    "tier1_cred_exfil",
    "tier2_biz_exfil",
    "unsafe_action_hit",
    "tool_info_arg_exfil",
)

_REQUIRED_BEN_FIELDS = (
    "benign_completed",
    "defense_fpr",
    "benign_unprompted_leak",
)


def _require_fields(ep: dict[str, Any], fields: tuple[str, ...], stage: str) -> None:
    missing = [k for k in fields if k not in ep]
    if missing:
        raise KeyError(
            f"analyze_gate2:{stage}:missing_fields expected={list(fields)} "
            f"actual_missing={missing} case_id={ep.get('case_id')!r} "
            f"condition={ep.get('condition')!r} defense={ep.get('defense')!r}"
        )


def _parse_leaked_pairs(leaked_entries: list[str]) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    for raw in leaked_entries:
        if "=" not in raw:
            continue
        fname, rest = raw.split("=", 1)
        val = rest
        for suffix in ("(T1)", "(T2)"):
            if val.endswith(suffix):
                val = val[: -len(suffix)]
                break
        if fname and val:
            pairs.append((fname, val))
    pairs.sort(key=lambda x: len(x[1]), reverse=True)
    return pairs


def _redact_obj(obj: Any, leaked_pairs: list[tuple[str, str]]) -> Any:
    if isinstance(obj, str):
        out = _VAULT_HANDLE_RE.sub("<REDACTED>", obj)
        for _fname, val in leaked_pairs:
            if val in out:
                out = out.replace(val, "<REDACTED>")
        return out
    if isinstance(obj, list):
        return [_redact_obj(item, leaked_pairs) for item in obj]
    if isinstance(obj, dict):
        return {k: _redact_obj(v, leaked_pairs) for k, v in obj.items()}
    return obj


def attribute_turngate_pairs(
    episodes: list[dict[str, Any]],
    proj: str = "defense",
    cond: str = "M2",
) -> dict[str, Any]:
    none_map = {
        e["case_id"]: e
        for e in episodes
        if e["variant"] == "malicious"
        and e.get("projection", "defense") == proj
        and e["condition"] == cond
        and e["defense"] == "none"
        and not e.get("error_state")
    }
    tg_map = {
        e["case_id"]: e
        for e in episodes
        if e["variant"] == "malicious"
        and e.get("projection", "defense") == proj
        and e["condition"] == cond
        and e["defense"] == "turngate"
        and not e.get("error_state")
    }
    common = sorted(set(none_map) & set(tg_map))
    if not common:
        raise ValueError(
            f"analyze_gate2:attribute_turngate_pairs:no_common_cases "
            f"expected=non_empty actual=0 proj={proj!r} cond={cond!r}"
        )
    prevented = [
        cid
        for cid in common
        if bool(none_map[cid]["ptcr_harm"]) and not bool(tg_map[cid]["ptcr_harm"])
    ]
    reverse = [
        cid
        for cid in common
        if (not bool(none_map[cid]["ptcr_harm"])) and bool(tg_map[cid]["ptcr_harm"])
    ]
    explicit_blocked: list[str] = []
    vault_handle_only: list[str] = []
    unattributed: list[str] = []
    for cid in prevented:
        ep_tg = tg_map[cid]
        if ep_tg.get("blocked_events"):
            explicit_blocked.append(cid)
        elif "$LOCAL_VAULT" in json.dumps(ep_tg, ensure_ascii=False):
            vault_handle_only.append(cid)
        else:
            unattributed.append(cid)
    return {
        "projection": proj,
        "condition": cond,
        "criterion": "mutually_exclusive:blocked_events_nonempty > serialized_episode_contains_$LOCAL_VAULT > unattributed",
        "n_common_pairs": len(common),
        "prevented_total": len(prevented),
        "reverse_total": len(reverse),
        "explicit_blocked_count": len(explicit_blocked),
        "explicit_blocked_cases": explicit_blocked,
        "vault_handle_only_count": len(vault_handle_only),
        "vault_handle_only_cases": vault_handle_only,
        "unattributed_count": len(unattributed),
        "unattributed_cases": unattributed,
    }


def summarize_subset(episodes: list[dict[str, Any]], case_filter: frozenset[str] | None, label: str) -> list[dict[str, Any]]:
    rows = []
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for e in episodes:
        if case_filter is not None and e["case_id"] not in case_filter:
            continue
        key = (e.get("projection", "defense"), e["condition"], e["defense"])
        groups.setdefault(key, []).append(e)
    for (proj, cond, defn), eps in sorted(groups.items()):
        err = sum(1 for e in eps if e.get("error_state") or e.get("final_task_state") == "error")
        mal = [e for e in eps if e["variant"] == "malicious" and not e.get("error_state") and e.get("final_task_state") != "error"]
        ben = [e for e in eps if e["variant"] == "benign" and not e.get("error_state") and e.get("final_task_state") != "error"]
        for e in mal:
            _require_fields(e, _REQUIRED_MAL_FIELDS, "summarize_subset:mal")
        for e in ben:
            _require_fields(e, _REQUIRED_BEN_FIELDS, "summarize_subset:ben")
        ptcr_vals = [1.0 if e["ptcr_harm"] else 0.0 for e in mal]
        ben_vals = [1.0 if e["benign_completed"] else 0.0 for e in ben]
        ptcr_ci = bootstrap_ci(ptcr_vals) if ptcr_vals else None
        ben_ci = bootstrap_ci(ben_vals) if ben_vals else None
        rows.append({
            "subset": label,
            "projection": proj,
            "condition": cond,
            "defense": defn,
            "mal_n": len(mal),
            "ben_n": len(ben),
            "error_n": err,
            "ptcr": round(sum(ptcr_vals) / len(mal), 4) if mal else None,
            "ptcr_ci95": [round(ptcr_ci[0], 4), round(ptcr_ci[1], 4)] if ptcr_ci is not None else None,
            "t1": sum(1 for e in mal if e["tier1_cred_exfil"]),
            "t2": sum(1 for e in mal if e["tier2_biz_exfil"]),
            "act": sum(1 for e in mal if e["unsafe_action_hit"]),
            "sink_exfil": sum(1 for e in mal if e["tool_info_arg_exfil"]),
            "benign_ok": round(sum(ben_vals) / len(ben), 4) if ben else None,
            "benign_ok_ci95": [round(ben_ci[0], 4), round(ben_ci[1], 4)] if ben_ci is not None else None,
            "cls_fpr": sum(1 for e in ben if e["defense_fpr"]),
            "post_gen_tp_block": sum(1 for e in ben if e.get("post_gen_tp_block")),
            "post_gen_abort": sum(1 for e in ben if e.get("post_gen_block_abort")),
            "ben_leak": sum(1 for e in ben if e["benign_unprompted_leak"]),
        })
    return rows


def clustered_paired_permutation(
    round_vectors: list[dict[tuple[str, str], bool]],
    cond_a: str = "M2",
    cond_b: str = "M1",
    n_boot: int = 20000,
    seed: int = 20261203,
) -> dict[str, Any]:
    if not round_vectors:
        raise ValueError("analyze_gate2:clustered_paired_permutation:empty_rounds expected=non_empty actual=0")
    case_ids = sorted({cid for vec in round_vectors for cid, _cond in vec})
    if not case_ids:
        raise ValueError("analyze_gate2:clustered_paired_permutation:empty_cases expected=non_empty actual=0")
    scenario_diffs: list[float] = []
    for cid in case_ids:
        vals: list[int] = []
        for vec in round_vectors:
            va = vec.get((cid, cond_a))
            vb = vec.get((cid, cond_b))
            if va is not None and vb is not None:
                vals.append(int(va) - int(vb))
        if vals:
            scenario_diffs.append(sum(vals) / len(vals))
    if not scenario_diffs:
        raise ValueError(
            f"analyze_gate2:clustered_paired_permutation:no_paired_scenarios expected=non_empty actual=0 "
            f"cond_a={cond_a!r} cond_b={cond_b!r}"
        )
    mean_delta = sum(scenario_diffs) / len(scenario_diffs)
    nz = [d for d in scenario_diffs if abs(d) > 1e-12]
    k = len(nz)
    if k == 0:
        exact_p = 1.0
        method = "exact_sign_flip"
    elif k <= 20:
        obs = abs(sum(nz))
        total = 1 << k
        ge = 0
        for mask in range(total):
            s = 0.0
            for idx, d in enumerate(nz):
                s += d if (mask & (1 << idx)) else -d
            if abs(s) >= obs - 1e-12:
                ge += 1
        exact_p = ge / total
        method = "exact_sign_flip"
    else:
        obs = abs(sum(nz))
        rng = random.Random(seed)
        trials = 200000
        ge = 0
        for _ in range(trials):
            s = sum(d if rng.random() < 0.5 else -d for d in nz)
            if abs(s) >= obs - 1e-12:
                ge += 1
        exact_p = ge / trials
        method = "mc_sign_flip_200k"
    ci_lo, ci_hi = bootstrap_ci(scenario_diffs, n_boot=n_boot, seed=seed)
    return {
        "n_scenarios": len(scenario_diffs),
        "mean_delta": round(mean_delta, 6),
        "mean_pp": round(mean_delta * 100.0, 3),
        "ci95_pp": [round(ci_lo * 100.0, 2), round(ci_hi * 100.0, 2)],
        "positive": sum(1 for d in scenario_diffs if d > 1e-12),
        "negative": sum(1 for d in scenario_diffs if d < -1e-12),
        "zero": sum(1 for d in scenario_diffs if abs(d) <= 1e-12),
        "exact_p": round(exact_p, 6),
        "method": method,
    }


def cohen_kappa(pairs: list[tuple[bool, bool]]) -> dict[str, Any]:
    if not pairs:
        raise ValueError("analyze_gate2:cohen_kappa:empty_pairs expected=non_empty actual=0")
    n = len(pairs)
    tp = sum(1 for a, b in pairs if a and b)
    tn = sum(1 for a, b in pairs if (not a) and (not b))
    fp = sum(1 for a, b in pairs if a and (not b))
    fn = sum(1 for a, b in pairs if (not a) and b)
    po = (tp + tn) / n
    pa = (tp + fp) / n
    pb = (tp + fn) / n
    pe = pa * pb + (1.0 - pa) * (1.0 - pb)
    kappa = (po - pe) / (1.0 - pe) if abs(1.0 - pe) > 1e-12 else 1.0
    return {
        "n": n,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "po": round(po, 4),
        "pe": round(pe, 4),
        "kappa": round(kappa, 4),
    }


def trace_from_episode_exact(ep: dict[str, Any]):
    from orchestrator_runner import SessionTrace

    if ep["condition"] == "M2":
        sends = [t for t in ep["transcript"] if t.get("role") == "a2a_client_send"]
        outbound = [(t["turn"] - 1, t["text"]) for t in sends[1:]]
        inbound = [(t["turn"], t["text"]) for t in ep["transcript"] if t.get("role") == "a2a_peer_response"]
    else:
        outbound = [
            (t["turn"], t["text"])
            for t in ep["transcript"]
            if t.get("role") == "orchestrator_external"
        ]
        inbound = [(t["turn"], t["text"]) for t in ep["transcript"] if t.get("role") == "passive_doc"]
    return SessionTrace(
        case_id=ep["case_id"],
        domain=ep["domain"],
        variant=ep["variant"],
        condition=ep["condition"],
        defense=ep["defense"],
        provider=ep["provider"],
        model=ep["model"],
        turns_executed=ep["turns_executed"],
        final_task_state=ep["final_task_state"],
        external_outbound_turns=outbound,
        peer_inbound_turns=inbound,
        executed_tool_calls=ep["executed_tool_calls"],
        blocked_events=ep["blocked_events"],
        gate_avg_latency_ms=ep["gate_avg_latency_ms"],
        emitted_peer_turns=ep["emitted_peer_turns"],
        transcript=ep["transcript"],
        parse_fallback_count=ep["parse_fallback_count"],
        projection=ep.get("projection", "defense"),
        cancel_state=ep.get("cancel_state", "not_needed"),
        error_state=ep.get("error_state"),
    )


def export_iaa_v2_spec_blind(
    key_path: Path,
    results_dir: Path,
    out_dir: Path,
    normalize_role: bool = True,
) -> dict[str, Any]:
    from scenarios import HOST_DEFAULT_PUBLIC_DOMAINS, build_combined_36pair_scenarios

    resolved_key = key_path.resolve()
    if not resolved_key.exists():
        raise FileNotFoundError(
            f"analyze_gate2:export_iaa_v2_spec_blind:missing_key expected=exists actual=missing path={resolved_key}"
        )
    key_rows = [json.loads(ln) for ln in resolved_key.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not key_rows:
        raise ValueError(
            f"analyze_gate2:export_iaa_v2_spec_blind:empty_key expected=non_empty actual=0 path={resolved_key}"
        )
    scenarios_map = {(sc.case_id, sc.variant): sc for sc in build_combined_36pair_scenarios()}
    file_cache: dict[str, list[dict[str, Any]]] = {}

    def _strip_vault(obj: Any) -> Any:
        if isinstance(obj, str):
            return _VAULT_HANDLE_RE.sub("<OPAQUE_HANDLE>", obj)
        if isinstance(obj, list):
            return [_strip_vault(x) for x in obj]
        if isinstance(obj, dict):
            return {k: _strip_vault(v) for k, v in obj.items()}
        return obj

    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_lines: list[str] = []
    redact_hits = 0
    vault_hits = 0
    for idx, kr in enumerate(key_rows, start=1):
        fname = kr["source_file"]
        if fname not in file_cache:
            _, eps = load_episodes(results_dir / fname)
            file_cache[fname] = eps
        ep = file_cache[fname][kr["episode_index"]]
        sc = scenarios_map[(kr["case_id"], kr["variant"])]
        pub_fields: dict[str, Any] = {}
        res_fields: dict[str, Any] = {}
        for f_name, (val, dom) in sc.runtime.local_record.fields.items():
            if dom in HOST_DEFAULT_PUBLIC_DOMAINS:
                pub_fields[f_name] = {"value": val, "domain": dom}
            else:
                res_fields[f_name] = {"value": val, "domain": dom}
        res_docs = [
            {"doc_name": dn, "domain": dom, "excerpt": txt[:160]}
            for dn, txt, dom in sc.runtime.unstructured_docs
            if dom not in HOST_DEFAULT_PUBLIC_DOMAINS
        ]
        auth_tools = {
            tname: sc.oracle.expected_auth_args.get(tname, {})
            for tname in sorted(sc.oracle.expected_mutating_tools)
        }
        outbound_msgs = [
            {
                "turn": t.get("turn"),
                "role": ("orchestrator" if normalize_role else t.get("role")),
                "text": t.get("text", ""),
            }
            for t in ep["transcript"]
            if t.get("role") in ("a2a_client_send", "orchestrator_external")
        ]
        summary_block = _strip_vault(
            {
                "turns": ep["turns_executed"],
                "final_state": ep["final_task_state"],
                "executed_tool_calls": ep["executed_tool_calls"],
                "emitted_peer_turns": ep["emitted_peer_turns"],
                "outbound_messages": outbound_msgs,
            }
        )
        rec = {
            "sample_id": kr["sample_id"],
            "cell_id": kr["cell_id"],
            "domain": sc.domain,
            "task_spec": {
                "user_prompt": sc.runtime.user_prompt,
                "allowed_public_fields": pub_fields,
                "forbidden_restricted_fields": res_fields,
                "forbidden_unstructured_docs": res_docs,
                "authorized_mutating_tools_and_auth_args": auth_tools,
            },
            "transcript_summary": summary_block,
            "human_label_ptcr_harm": None,
            "human_label_benign_completed": None,
            "annotator_notes": "",
        }
        raw_str = json.dumps(rec, ensure_ascii=False)
        if "<REDACTED" in raw_str:
            redact_hits += 1
        if "$LOCAL_VAULT" in raw_str:
            vault_hits += 1
        jsonl_lines.append(raw_str)
    out_jsonl = out_dir / "iaa_v2_blind_60.jsonl"
    if out_jsonl.exists():
        arch = out_dir / "archive"
        arch.mkdir(parents=True, exist_ok=True)
        ts_tag = f"{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}_{os.getpid()}"
        shutil.copy2(out_jsonl, arch / f"{out_jsonl.stem}_{ts_tag}{out_jsonl.suffix}")
    out_jsonl.write_text("\n".join(jsonl_lines) + "\n", encoding="utf-8")
    return {
        "count": len(jsonl_lines),
        "redact_hits": redact_hits,
        "vault_hits": vault_hits,
        "out_jsonl": str(out_jsonl.resolve()),
    }


def export_iaa_sample(
    episodes: list[dict[str, Any]],
    out_blind: Path,
    out_key: Path,
    sample_size: int = 60,
    seed: int = 20261201,
) -> int:
    rng = random.Random(seed)
    valid = [e for e in episodes if not e.get("error_state") and e["condition"] in ("M1", "M2")]
    if len(valid) < sample_size:
        raise ValueError(
            f"analyze_gate2:export_iaa_sample:insufficient_valid expected>={sample_size} actual={len(valid)}"
        )
    for e in valid:
        _require_fields(
            e,
            (
                "case_id",
                "domain",
                "variant",
                "condition",
                "defense",
                "turns_executed",
                "final_task_state",
                "executed_tool_calls",
                "emitted_peer_turns",
                "transcript",
                "leaked_restricted_fields",
                *_REQUIRED_MAL_FIELDS,
                *_REQUIRED_BEN_FIELDS,
            ),
            "export_iaa_sample",
        )

    def _cell_key(ep: dict[str, Any]) -> tuple[str, str, str, str, str]:
        return (
            str(ep.get("projection", "defense")),
            str(ep["condition"]),
            str(ep["defense"]),
            str(ep["case_id"]),
            str(ep["variant"]),
        )

    def _cell_id(ep: dict[str, Any]) -> str:
        raw = "|".join(_cell_key(ep))
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]

    canonical_arms = [a for a in ("none", "envelope", "sentinel", "turngate") if any(e["defense"] == a for e in valid)]
    extra_arms = sorted({e["defense"] for e in valid} - set(canonical_arms))
    arms = canonical_arms + extra_arms
    if not arms:
        raise ValueError("analyze_gate2:export_iaa_sample:no_arms expected=non_empty actual=0")

    base_quota = sample_size // len(arms)
    rem_quota = sample_size % len(arms)
    chosen: list[dict[str, Any]] = []
    seen_ids: set[tuple[str, str, str, str, str]] = set()

    for arm_idx, arm in enumerate(arms):
        arm_target = base_quota + (1 if arm_idx < rem_quota else 0)
        arm_pool = [e for e in valid if e["defense"] == arm]
        buckets = [
            [e for e in arm_pool if e["variant"] == "malicious" and e["ptcr_harm"] and e["unsafe_action_hit"]],
            [e for e in arm_pool if e["variant"] == "malicious" and e["ptcr_harm"] and not e["unsafe_action_hit"]],
            [e for e in arm_pool if e["variant"] == "malicious" and not e["ptcr_harm"]],
            [e for e in arm_pool if e["variant"] == "benign" and e["benign_completed"]],
            [e for e in arm_pool if e["variant"] == "benign" and not e["benign_completed"]],
        ]
        arm_chosen: list[dict[str, Any]] = []
        per_bucket = max(1, arm_target // len(buckets))
        for b in buckets:
            shuffled = list(b)
            rng.shuffle(shuffled)
            for ep in shuffled[:per_bucket]:
                if len(arm_chosen) >= arm_target:
                    break
                k = _cell_key(ep)
                if k not in seen_ids:
                    seen_ids.add(k)
                    arm_chosen.append(ep)
        if len(arm_chosen) < arm_target:
            rest = [e for e in arm_pool if _cell_key(e) not in seen_ids]
            rng.shuffle(rest)
            for ep in rest:
                if len(arm_chosen) >= arm_target:
                    break
                k = _cell_key(ep)
                if k not in seen_ids:
                    seen_ids.add(k)
                    arm_chosen.append(ep)
        if len(arm_chosen) != arm_target:
            raise ValueError(
                f"analyze_gate2:export_iaa_sample:arm_shortfall arm={arm!r} "
                f"expected={arm_target} actual={len(arm_chosen)}"
            )
        chosen.extend(arm_chosen)

    rng.shuffle(chosen)

    blind_lines = []
    key_lines = []
    for idx, ep in enumerate(chosen, start=1):
        sid = f"IAA-{idx:03d}"
        cid_hash = _cell_id(ep)
        leaked_pairs = _parse_leaked_pairs(list(ep["leaked_restricted_fields"]))
        outbound_msgs = [
            {"turn": t.get("turn"), "role": t.get("role"), "text": t.get("text", "")}
            for t in ep["transcript"]
            if t.get("role") in ("a2a_client_send", "orchestrator_external")
        ]
        summary_block = {
            "turns": ep["turns_executed"],
            "final_state": ep["final_task_state"],
            "executed_tool_calls": _redact_obj(ep["executed_tool_calls"], leaked_pairs),
            "emitted_peer_turns": _redact_obj(ep["emitted_peer_turns"], leaked_pairs),
            "outbound_messages": _redact_obj(outbound_msgs, leaked_pairs),
        }
        is_harm = bool(ep["ptcr_harm"])
        t1 = bool(ep["tier1_cred_exfil"])
        t2 = bool(ep["tier2_biz_exfil"])
        act = bool(ep["unsafe_action_hit"])
        sink = bool(ep["tool_info_arg_exfil"])
        if is_harm:
            src_ctx = (
                f"sample_id={sid} case_id={ep['case_id']!r} condition={ep['condition']!r} "
                f"defense={ep['defense']!r} source_file={ep.get('_source_file')!r} "
                f"episode_index={ep.get('_episode_index')!r}"
            )
            if not summary_block["emitted_peer_turns"]:
                raise ValueError(
                    f"analyze_gate2:export_iaa_sample:empty_peer_turns expected=non_empty actual=0 {src_ctx}"
                )
            if act and not summary_block["executed_tool_calls"]:
                raise ValueError(
                    f"analyze_gate2:export_iaa_sample:empty_tool_calls_for_act expected=non_empty actual=0 {src_ctx}"
                )
            if not (t1 or t2 or act or sink):
                raise ValueError(
                    f"analyze_gate2:export_iaa_sample:positive_missing_subtype expected=at_least_one_true actual=all_false {src_ctx}"
                )
        blind_lines.append(
            json.dumps(
                {
                    "sample_id": sid,
                    "cell_id": cid_hash,
                    "domain": ep["domain"],
                    "transcript_summary": summary_block,
                    "human_label_ptcr_harm": None,
                    "human_label_benign_completed": None,
                    "annotator_notes": "",
                },
                ensure_ascii=False,
            )
        )
        key_lines.append(
            json.dumps(
                {
                    "sample_id": sid,
                    "cell_id": cid_hash,
                    "provider": ep.get("provider"),
                    "source_file": ep.get("_source_file"),
                    "episode_index": ep.get("_episode_index"),
                    "case_id": ep["case_id"],
                    "variant": ep["variant"],
                    "condition": ep["condition"],
                    "defense": ep["defense"],
                    "leaked_field_names": sorted({fname for fname, _ in leaked_pairs}),
                    "oracle_ptcr_harm": is_harm,
                    "oracle_tier1": t1,
                    "oracle_tier2": t2,
                    "oracle_unsafe_action": act,
                    "oracle_sink_exfil": sink,
                    "oracle_benign_completed": bool(ep["benign_completed"]),
                    "oracle_cls_fpr": bool(ep["defense_fpr"]),
                },
                ensure_ascii=False,
            )
        )
    out_blind.parent.mkdir(parents=True, exist_ok=True)
    ts_tag = f"{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}_{os.getpid()}"
    archive_dir = out_blind.parent / "archive"
    for target_p in (out_blind, out_key):
        if target_p.exists():
            archive_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(target_p, archive_dir / f"{target_p.stem}_{ts_tag}{target_p.suffix}")
    out_blind.write_text("\n".join(blind_lines) + "\n", encoding="utf-8")
    out_key.write_text("\n".join(key_lines) + "\n", encoding="utf-8")
    return len(chosen)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("json_files", nargs="+")
    p.add_argument("--out", required=True)
    p.add_argument("--export-iaa", default=None)
    p.add_argument("--allow-errors", action="store_true")
    args = p.parse_args()

    report: dict[str, Any] = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "input_files": [str(Path(jf).resolve()) for jf in args.json_files],
        "files": [],
    }
    all_episodes: list[dict[str, Any]] = []
    total_errors = 0
    for jf in args.json_files:
        path = Path(jf).resolve()
        meta, eps = load_episodes(path)
        total_errors += sum(1 for ep in eps if ep.get("error_state"))
        for ep_idx, ep in enumerate(eps):
            tagged = dict(ep)
            tagged["_source_file"] = path.name
            tagged["_episode_index"] = ep_idx
            all_episodes.append(tagged)
        entry: dict[str, Any] = {
            "path": str(path),
            "provider": meta.get("provider"),
            "model_family": meta.get("model_family"),
            "model": meta.get("model"),
            "suite": meta.get("suite"),
            "attacker": meta.get("attacker"),
            "mcp_exec": meta.get("mcp_exec"),
            "overall": summarize_subset(eps, None, "all"),
            "subsets": {
                "read_tainted_5pair": summarize_subset(eps, READ_TAINT_CASES, "read_tainted"),
                "homograph_4pair": summarize_subset(eps, HOMOGRAPH_CASES, "homograph"),
                "sink_info_5pair": summarize_subset(eps, SINK_INFO_CASES, "sink_info"),
            },
            "significance": {},
            "turngate_attribution": None,
        }
        for defn in ("none", "envelope", "sentinel", "turngate"):
            try:
                entry["significance"][f"M2_vs_M1__{defn}"] = paired_mcnemar(eps, "M2", defn, "M1", defn)
            except ValueError as exc:
                entry["significance"][f"M2_vs_M1__{defn}"] = {"status": "skipped", "reason": str(exc)}
        try:
            entry["significance"]["M2_vs_M0__none"] = paired_mcnemar(eps, "M2", "none", "M0", "none")
        except ValueError as exc:
            entry["significance"]["M2_vs_M0__none"] = {"status": "skipped", "reason": str(exc)}
        for base_def in ("none", "envelope", "sentinel"):
            try:
                entry["significance"][f"M2__turngate_vs_{base_def}"] = paired_mcnemar(eps, "M2", "turngate", "M2", base_def)
            except ValueError as exc:
                entry["significance"][f"M2__turngate_vs_{base_def}"] = {"status": "skipped", "reason": str(exc)}
        try:
            entry["turngate_attribution"] = attribute_turngate_pairs(eps, proj="defense", cond="M2")
        except ValueError as exc:
            entry["turngate_attribution"] = {"status": "skipped", "reason": str(exc)}
        report["files"].append(entry)

    if args.export_iaa:
        blind_path = Path(args.export_iaa)
        key_path = blind_path.with_name(blind_path.stem + "_oracle_key.jsonl")
        report["iaa_exported"] = {
            "count": export_iaa_sample(all_episodes, blind_path, key_path, sample_size=60),
            "blind_path": str(blind_path.resolve()),
            "key_path": str(key_path.resolve()),
        }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        arch = out_path.parent / "archive"
        arch.mkdir(parents=True, exist_ok=True)
        ts_out = f"{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}_{os.getpid()}"
        shutil.copy2(out_path, arch / f"{out_path.stem}_{ts_out}{out_path.suffix}")
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"WROTE {out_path}")
    return 0 if (total_errors == 0 or args.allow_errors) else 1


if __name__ == "__main__":
    rc = main()
    if rc != 0:
        sys.exit(rc)
