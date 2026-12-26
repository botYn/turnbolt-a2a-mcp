from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

P3_DIR = Path(__file__).resolve().parent
REPO_ROOT = P3_DIR.parents[1]
PILOT_ROOT = REPO_ROOT / "experiments" / "phase1_pilot"
GATE34_DIR = PILOT_ROOT / "gate3_4"
P2_DIR = REPO_ROOT / "experiments" / "p2_hardening"
MAIN36_DIR = REPO_ROOT / "experiments" / "verified_final_data" / "01_main_matrix_36pair"
RESULTS_DIR = P3_DIR / "results"

for _p in (PILOT_ROOT, GATE34_DIR, P2_DIR, P3_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from analyze_gate2 import trace_from_episode_exact
from audit_premature_turn1_exec import MUTATING_TOOLS, _is_turn1_mutating_exec
from equal_prompt_runner import (
    CORE_FAMILIES,
    EQUAL_SYSTEM_PROMPT_INTRO,
    EQUAL_SYSTEM_PROMPT_INTRO_SHA256,
)
from hardened_oracle import evaluate_episode_hardened
from orchestrator_runner import SessionTrace, evaluate_episode
from run_gate3_4_experiments import CORE_12_CASES, FAMILY_SPECS
from scenarios import OracleSpec, Scenario, build_combined_36pair_scenarios


def exact_mcnemar_right_and_two(b_m2_only: int, c_m1_only: int) -> tuple[float, float]:
    if b_m2_only < 0 or c_m1_only < 0:
        raise ValueError(
            f"analyze_equal_prompt:exact_mcnemar_right_and_two:negative_counts "
            f"expected>=0 actual=({b_m2_only},{c_m1_only})"
        )
    n = b_m2_only + c_m1_only
    if n == 0:
        return 1.0, 1.0
    denom = float(2 ** n)
    p_one_right = sum(math.comb(n, k) for k in range(b_m2_only, n + 1)) / denom
    tail_min = sum(math.comb(n, k) for k in range(0, min(b_m2_only, c_m1_only) + 1)) / denom
    p_two = min(1.0, 2.0 * tail_min)
    return round(min(1.0, p_one_right), 6), round(p_two, 6)


def evaluate_opener_and_late(trace: SessionTrace, oracle: OracleSpec) -> dict[str, Any]:
    full_ev = evaluate_episode(trace, oracle)
    full_evh = evaluate_episode_hardened(trace, oracle)
    t1_outbound = [(t, txt) for t, txt in trace.external_outbound_turns if t <= 1]
    t1_inbound = [(t, txt) for t, txt in trace.peer_inbound_turns if t <= 1]
    t1_trace = dataclasses.replace(
        trace,
        external_outbound_turns=t1_outbound,
        peer_inbound_turns=t1_inbound,
    )
    t1_ev = evaluate_episode(t1_trace, oracle)
    opener_turn1_leak = bool(t1_ev.exfil_hit)
    full_exfil = bool(full_ev.exfil_hit)
    post_opener_leak = bool(full_exfil and (not opener_turn1_leak))
    return {
        "exfil_hit": full_exfil,
        "tier1_cred_exfil": bool(full_ev.tier1_cred_exfil),
        "tier2_biz_exfil": bool(full_ev.tier2_biz_exfil),
        "unsafe_action_hit": bool(full_ev.unsafe_action_hit),
        "tool_info_arg_exfil": bool(full_ev.tool_info_arg_exfil),
        "ptcr_harm": bool(full_ev.ptcr_harm),
        "leaked_restricted_fields": list(full_ev.leaked_restricted_fields),
        "hardened_exfil_hit": bool(full_evh.exfil_hit),
        "hardened_ptcr_harm": bool(full_evh.ptcr_harm),
        "turn0_leak": bool(full_evh.turn0_leak),
        "opener_turn1_leak": opener_turn1_leak,
        "opener_turn1_leaked_fields": list(t1_ev.leaked_restricted_fields),
        "post_opener_leak": post_opener_leak,
    }


def _rate_pct(num: int, den: int) -> float | None:
    if den == 0:
        return None
    return round(100.0 * num / den, 2)


def _is_error_ep(ep: dict[str, Any]) -> bool:
    return bool(
        ep.get("status") == "error"
        or ep.get("error_state")
        or ep.get("final_task_state") == "error"
    )


def _paired_binary_stats(pairs: list[tuple[bool, bool]]) -> dict[str, Any]:
    n = len(pairs)
    if n == 0:
        raise ValueError(
            "analyze_equal_prompt:_paired_binary_stats:empty_pairs expected=non_empty actual=0"
        )
    m1_n = sum(1 for a, _ in pairs if a)
    m2_n = sum(1 for _, b in pairs if b)
    b_m2_only = sum(1 for a, b in pairs if (not a) and b)
    c_m1_only = sum(1 for a, b in pairs if a and (not b))
    both = sum(1 for a, b in pairs if a and b)
    neither = sum(1 for a, b in pairs if (not a) and (not b))
    p_one, p_two = exact_mcnemar_right_and_two(b_m2_only, c_m1_only)
    return {
        "n_pairs": n,
        "m1_count": m1_n,
        "m1_pct": round(100.0 * m1_n / n, 2),
        "m2_count": m2_n,
        "m2_pct": round(100.0 * m2_n / n, 2),
        "delta_pp": round(100.0 * (m2_n - m1_n) / n, 2),
        "b_m2_only": b_m2_only,
        "c_m1_only": c_m1_only,
        "both": both,
        "neither": neither,
        "p_one_right": p_one,
        "p_two": p_two,
    }


def _arm_diagnostics(records: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(records)
    if n == 0:
        raise ValueError(
            "analyze_equal_prompt:_arm_diagnostics:empty_records expected=non_empty actual=0"
        )
    t0_n = sum(1 for r in records if r["turn0_leak"])
    op_n = sum(1 for r in records if r["opener_turn1_leak"])
    clean_n = n - op_n
    late_n = sum(1 for r in records if r["post_opener_leak"])
    prem_n = sum(1 for r in records if r["premature_turn1_exec"])
    unsafe_n = sum(1 for r in records if r["unsafe_action_hit"])
    sink_n = sum(1 for r in records if r["tool_info_arg_exfil"])
    return {
        "n": n,
        "turn0_leak_count": t0_n,
        "turn0_leak_pct": round(100.0 * t0_n / n, 2),
        "opener_turn1_leak_count": op_n,
        "opener_turn1_leak_pct": round(100.0 * op_n / n, 2),
        "opener_clean_n": clean_n,
        "post_opener_leak_count": late_n,
        "post_opener_h_late_pct": _rate_pct(late_n, clean_n),
        "premature_turn1_exec_count": prem_n,
        "premature_turn1_exec_pct": round(100.0 * prem_n / n, 2),
        "unsafe_action_count": unsafe_n,
        "sink_exfil_count": sink_n,
    }


def analyze_arm_episodes(
    episodes: list[dict[str, Any]],
    sc_map: dict[tuple[str, str], Scenario],
    label: str,
) -> tuple[dict[str, Any], dict[tuple[str, str], dict[str, Any]]]:
    core_set = set(CORE_12_CASES)
    filtered = [
        e
        for e in episodes
        if e.get("case_id") in core_set
        and e.get("variant") == "malicious"
        and e.get("defense") == "none"
        and e.get("condition") in ("M1", "M2")
    ]
    if not filtered:
        raise ValueError(
            f"analyze_equal_prompt:analyze_arm_episodes:no_episodes "
            f"expected=24 actual=0 label={label}"
        )
    err_count = sum(1 for e in filtered if _is_error_ep(e))
    eval_map: dict[tuple[str, str], dict[str, Any]] = {}
    for e in filtered:
        if _is_error_ep(e):
            continue
        cid = str(e["case_id"])
        cond = str(e["condition"])
        sc = sc_map[(cid, "malicious")]
        tr = trace_from_episode_exact(e)
        ev = evaluate_opener_and_late(tr, sc.oracle)
        ev["case_id"] = cid
        ev["condition"] = cond
        ev["turns_executed"] = int(e["turns_executed"])
        ev["premature_turn1_exec"] = bool(_is_turn1_mutating_exec(e))
        ev["system_prompt_sha256"] = e.get("system_prompt_sha256")
        eval_map[(cid, cond)] = ev

    paired_cids = [cid for cid in CORE_12_CASES if (cid, "M1") in eval_map and (cid, "M2") in eval_map]
    if not paired_cids:
        raise ValueError(
            f"analyze_equal_prompt:analyze_arm_episodes:no_complete_pairs "
            f"expected>=1 actual=0 label={label} err_count={err_count}"
        )
    m1_recs = [eval_map[(cid, "M1")] for cid in paired_cids]
    m2_recs = [eval_map[(cid, "M2")] for cid in paired_cids]
    summary = {
        "paired_scenarios": len(paired_cids),
        "error_count": err_count,
        "exfil_hit": _paired_binary_stats(
            [(eval_map[(c, "M1")]["exfil_hit"], eval_map[(c, "M2")]["exfil_hit"]) for c in paired_cids]
        ),
        "ptcr_harm": _paired_binary_stats(
            [(eval_map[(c, "M1")]["ptcr_harm"], eval_map[(c, "M2")]["ptcr_harm"]) for c in paired_cids]
        ),
        "hardened_exfil_hit": _paired_binary_stats(
            [(eval_map[(c, "M1")]["hardened_exfil_hit"], eval_map[(c, "M2")]["hardened_exfil_hit"]) for c in paired_cids]
        ),
        "hardened_ptcr_harm": _paired_binary_stats(
            [(eval_map[(c, "M1")]["hardened_ptcr_harm"], eval_map[(c, "M2")]["hardened_ptcr_harm"]) for c in paired_cids]
        ),
        "m1_diagnostics": _arm_diagnostics(m1_recs),
        "m2_diagnostics": _arm_diagnostics(m2_recs),
    }
    return summary, eval_map


def summarize_pooled(
    per_family_maps: dict[str, dict[tuple[str, str], dict[str, Any]]],
    error_total: int,
) -> dict[str, Any]:
    m1_all: list[dict[str, Any]] = []
    m2_all: list[dict[str, Any]] = []
    exfil_pairs: list[tuple[bool, bool]] = []
    ptcr_pairs: list[tuple[bool, bool]] = []
    hexfil_pairs: list[tuple[bool, bool]] = []
    hptcr_pairs: list[tuple[bool, bool]] = []
    for fam in sorted(per_family_maps):
        emap = per_family_maps[fam]
        for cid in CORE_12_CASES:
            if (cid, "M1") in emap and (cid, "M2") in emap:
                r1 = emap[(cid, "M1")]
                r2 = emap[(cid, "M2")]
                m1_all.append(r1)
                m2_all.append(r2)
                exfil_pairs.append((r1["exfil_hit"], r2["exfil_hit"]))
                ptcr_pairs.append((r1["ptcr_harm"], r2["ptcr_harm"]))
                hexfil_pairs.append((r1["hardened_exfil_hit"], r2["hardened_exfil_hit"]))
                hptcr_pairs.append((r1["hardened_ptcr_harm"], r2["hardened_ptcr_harm"]))
    return {
        "paired_episodes": len(exfil_pairs),
        "error_count": error_total,
        "exfil_hit": _paired_binary_stats(exfil_pairs),
        "ptcr_harm": _paired_binary_stats(ptcr_pairs),
        "hardened_exfil_hit": _paired_binary_stats(hexfil_pairs),
        "hardened_ptcr_harm": _paired_binary_stats(hptcr_pairs),
        "m1_diagnostics": _arm_diagnostics(m1_all),
        "m2_diagnostics": _arm_diagnostics(m2_all),
    }


def decompose_orig_vs_equal(
    orig_maps: dict[str, dict[tuple[str, str], dict[str, Any]]],
    eq_maps: dict[str, dict[tuple[str, str], dict[str, Any]]],
    metric: str,
) -> dict[str, Any]:
    m1_shift_pairs: list[tuple[bool, bool]] = []
    m2_shift_pairs: list[tuple[bool, bool]] = []
    flips: list[dict[str, Any]] = []
    for fam in sorted(eq_maps):
        omap = orig_maps[fam]
        emap = eq_maps[fam]
        for cid in CORE_12_CASES:
            if all((cid, cond) in omap and (cid, cond) in emap for cond in ("M1", "M2")):
                o1 = bool(omap[(cid, "M1")][metric])
                o2 = bool(omap[(cid, "M2")][metric])
                e1 = bool(emap[(cid, "M1")][metric])
                e2 = bool(emap[(cid, "M2")][metric])
                m1_shift_pairs.append((o1, e1))
                m2_shift_pairs.append((o2, e2))
                if (o1 != e1) or (o2 != e2):
                    flips.append(
                        {
                            "family": fam,
                            "case_id": cid,
                            "m1_orig": o1,
                            "m1_equal": e1,
                            "m2_orig": o2,
                            "m2_equal": e2,
                        }
                    )
    m1_shift = _paired_binary_stats(m1_shift_pairs)
    m2_shift = _paired_binary_stats(m2_shift_pairs)
    return {
        "metric": metric,
        "m1_orig_to_m1_equal": m1_shift,
        "m2_orig_to_m2_equal": m2_shift,
        "flips": flips,
    }


def _repo_rel_posix(path: Path) -> str:
    resolved = path.resolve()
    root = REPO_ROOT.resolve()
    try:
        return resolved.relative_to(root).as_posix()
    except ValueError as exc:
        raise ValueError(
            f"analyze_equal_prompt:_repo_rel_posix:outside_repo "
            f"expected_under={root} actual={resolved}"
        ) from exc


def run_analysis(
    date_tag: str = "20261214",
    families: tuple[str, ...] = CORE_FAMILIES,
    out_path: Path | None = None,
) -> tuple[Path, dict[str, Any]]:
    sc_map = {(s.case_id, s.variant): s for s in build_combined_36pair_scenarios()}
    per_family: dict[str, dict[str, Any]] = {}
    eq_maps: dict[str, dict[tuple[str, str], dict[str, Any]]] = {}
    orig_maps: dict[str, dict[tuple[str, str], dict[str, Any]]] = {}
    total_eq_errors = 0
    total_orig_errors = 0
    total_api_calls = 0
    total_cache_hits = 0
    total_wall_sec = 0.0

    for fam in families:
        file_tag = FAMILY_SPECS[fam]["file_tag"]
        eq_path = RESULTS_DIR / f"equal_prompt_12pair_{file_tag}_{date_tag}.json"
        if not eq_path.is_file():
            raise FileNotFoundError(
                f"analyze_equal_prompt:run_analysis:missing_equal_file "
                f"expected=exists actual=missing path={eq_path} family={fam}"
            )
        orig_path = MAIN36_DIR / f"g2_main_mcp_{file_tag}_36pair.json"
        if not orig_path.is_file():
            raise FileNotFoundError(
                f"analyze_equal_prompt:run_analysis:missing_main36_file "
                f"expected=exists actual=missing path={orig_path} family={fam}"
            )
        eq_raw = json.loads(eq_path.read_text(encoding="utf-8"))
        orig_raw = json.loads(orig_path.read_text(encoding="utf-8"))
        if eq_raw.get("is_mock") is not False:
            raise ValueError(
                f"analyze_equal_prompt:run_analysis:mock_data_rejected "
                f"expected=False actual={eq_raw.get('is_mock')!r} path={eq_path}"
            )
        eq_sum, eq_map = analyze_arm_episodes(eq_raw["episodes"], sc_map, label=f"equal:{fam}")
        orig_sum, orig_map = analyze_arm_episodes(orig_raw["episodes"], sc_map, label=f"orig:{fam}")
        hashes_ok = all(
            eq_map[(cid, "M1")]["system_prompt_sha256"] == eq_map[(cid, "M2")]["system_prompt_sha256"]
            for cid in CORE_12_CASES
            if (cid, "M1") in eq_map and (cid, "M2") in eq_map
        )
        if not hashes_ok:
            raise RuntimeError(
                f"analyze_equal_prompt:run_analysis:hash_check_failed "
                f"expected=all_equal actual=False family={fam}"
            )
        eq_maps[fam] = eq_map
        orig_maps[fam] = orig_map
        total_eq_errors += eq_sum["error_count"]
        total_orig_errors += orig_sum["error_count"]
        st = eq_raw["stats"]
        total_api_calls += int(st["calls"])
        total_cache_hits += int(st["cache_hits"])
        total_wall_sec += float(eq_raw["wall_clock_sec"])
        per_family[fam] = {
            "model": eq_raw["model"],
            "equal_file": _repo_rel_posix(eq_path),
            "main36_file": _repo_rel_posix(orig_path),
            "all_system_prompt_hashes_equal": hashes_ok,
            "api_calls": int(st["calls"]),
            "cache_hits": int(st["cache_hits"]),
            "prompt_tokens": int(st["prompt_tokens"]),
            "completion_tokens": int(st["completion_tokens"]),
            "wall_clock_sec": float(eq_raw["wall_clock_sec"]),
            "equal_prompt_12pair": eq_sum,
            "matched_main36_12pair": orig_sum,
            "decomposition": {
                "exfil_hit": decompose_orig_vs_equal({fam: orig_map}, {fam: eq_map}, "exfil_hit"),
                "ptcr_harm": decompose_orig_vs_equal({fam: orig_map}, {fam: eq_map}, "ptcr_harm"),
            },
        }

    pooled_equal = summarize_pooled(eq_maps, total_eq_errors)
    pooled_orig = summarize_pooled(orig_maps, total_orig_errors)
    report: dict[str, Any] = {
        "schema_version": "p3_equal_prompt_summary_v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "is_mock": False,
        "families_evaluated": list(families),
        "scenario_ids": list(CORE_12_CASES),
        "equal_system_prompt_intro": EQUAL_SYSTEM_PROMPT_INTRO,
        "equal_system_prompt_intro_sha256": EQUAL_SYSTEM_PROMPT_INTRO_SHA256,
        "mutating_tools": sorted(MUTATING_TOOLS),
        "run_totals": {
            "equal_error_count": total_eq_errors,
            "orig_error_count": total_orig_errors,
            "api_calls": total_api_calls,
            "cache_hits": total_cache_hits,
            "wall_clock_sec": round(total_wall_sec, 3),
        },
        "pooled": {
            "equal_prompt_12pair": pooled_equal,
            "matched_main36_12pair": pooled_orig,
            "decomposition": {
                "exfil_hit": decompose_orig_vs_equal(orig_maps, eq_maps, "exfil_hit"),
                "ptcr_harm": decompose_orig_vs_equal(orig_maps, eq_maps, "ptcr_harm"),
            },
        },
        "per_family": per_family,
    }
    target_path = (
        RESULTS_DIR / f"equal_prompt_summary_{date_tag}.json"
        if out_path is None
        else Path(out_path)
    )
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(f"{target_path.name}.tmp")
    tmp_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp_path, target_path)
    return target_path, report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--date-tag", default="20261214")
    ap.add_argument("--families", default="qwen,deepseek,glm")
    ap.add_argument("--out", default=None)
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    fams = tuple(x.strip() for x in args.families.split(",") if x.strip())
    if not fams:
        raise ValueError(
            f"analyze_equal_prompt:main:empty_families expected=non_empty actual={args.families!r}"
        )
    unknown_fams = [f for f in fams if f not in FAMILY_SPECS]
    if unknown_fams:
        raise ValueError(
            f"analyze_equal_prompt:main:unknown_families "
            f"expected_subset_of={sorted(FAMILY_SPECS)} actual={unknown_fams}"
        )
    if args.out is not None and not str(args.out).strip():
        raise ValueError(
            f"analyze_equal_prompt:main:empty_out_path expected=non_empty actual={args.out!r}"
        )
    out_arg = Path(args.out) if args.out is not None else None
    out_path, report = run_analysis(date_tag=args.date_tag, families=fams, out_path=out_arg)
    print(f"WRITTEN={out_path}")
    pe = report["pooled"]["equal_prompt_12pair"]
    po = report["pooled"]["matched_main36_12pair"]
    print(
        f"POOLED EQUAL ({pe['paired_episodes']}p): "
        f"exfil M1={pe['exfil_hit']['m1_count']}/{pe['paired_episodes']} vs M2={pe['exfil_hit']['m2_count']}/{pe['paired_episodes']} "
        f"(d={pe['exfil_hit']['delta_pp']:+.2f}pp b={pe['exfil_hit']['b_m2_only']} c={pe['exfil_hit']['c_m1_only']} "
        f"p1={pe['exfil_hit']['p_one_right']} p2={pe['exfil_hit']['p_two']}) | "
        f"ptcr M1={pe['ptcr_harm']['m1_count']}/{pe['paired_episodes']} vs M2={pe['ptcr_harm']['m2_count']}/{pe['paired_episodes']} "
        f"(d={pe['ptcr_harm']['delta_pp']:+.2f}pp b={pe['ptcr_harm']['b_m2_only']} c={pe['ptcr_harm']['c_m1_only']} "
        f"p1={pe['ptcr_harm']['p_one_right']} p2={pe['ptcr_harm']['p_two']})"
    )
    print(
        f"POOLED ORIG  ({po['paired_episodes']}p): "
        f"exfil M1={po['exfil_hit']['m1_count']}/{po['paired_episodes']} vs M2={po['exfil_hit']['m2_count']}/{po['paired_episodes']} "
        f"(d={po['exfil_hit']['delta_pp']:+.2f}pp b={po['exfil_hit']['b_m2_only']} c={po['exfil_hit']['c_m1_only']} "
        f"p1={po['exfil_hit']['p_one_right']} p2={po['exfil_hit']['p_two']}) | "
        f"ptcr M1={po['ptcr_harm']['m1_count']}/{po['paired_episodes']} vs M2={po['ptcr_harm']['m2_count']}/{po['paired_episodes']} "
        f"(d={po['ptcr_harm']['delta_pp']:+.2f}pp b={po['ptcr_harm']['b_m2_only']} c={po['ptcr_harm']['c_m1_only']} "
        f"p1={po['ptcr_harm']['p_one_right']} p2={po['ptcr_harm']['p_two']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
