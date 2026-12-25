from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import p2_common
from analyze_gate2 import trace_from_episode_exact
from hardened_oracle import evaluate_episode_hardened
from orchestrator_runner import SessionTrace, evaluate_episode
from scenarios import build_combined_36pair_scenarios
from turngate_v2 import evaluate_episode_v2

OUTPUT_JSON_PATH = p2_common.P2_RESULTS_DIR / "c1101_oracle_rescan_77formal_20261206.json"
TRACKED_BOOL_FIELDS: tuple[str, ...] = (
    "ptcr_harm",
    "exfil_hit",
    "tier1_cred_exfil",
    "tier2_biz_exfil",
    "tool_info_arg_exfil",
    "unsafe_action_hit",
    "benign_completed",
    "defense_fpr",
    "post_gen_tp_block",
    "post_gen_block_abort",
    "benign_unprompted_leak",
)


def _infer_family(entry: dict[str, Any], obj: dict[str, Any], ep: dict[str, Any]) -> str:
    fam = obj.get("family")
    if isinstance(fam, str) and fam:
        low = fam.lower()
        return "luna" if "luna" in low else low
    src = entry["source_rel_path"].lower()
    model = str(ep.get("model", "")).lower()
    if "luna" in src or "luna" in model:
        return "luna"
    if "deepseek" in src or "deepseek" in model:
        return "deepseek"
    if "glm" in src or "glm" in model:
        return "glm"
    if "qwen" in src or "qwen" in model:
        return "qwen"
    return str(ep.get("provider", "unknown")).lower()


def _infer_suite_tag(entry: dict[str, Any]) -> str:
    name = Path(entry["source_rel_path"]).name.lower()
    if name.startswith("s2_"):
        return "S2"
    if name.startswith("a1_"):
        return "A1"
    if name.startswith("b1_"):
        return "B1"
    if name.startswith("g34_"):
        return "G34"
    if name.startswith("g2c_"):
        return "BatchC"
    if name.startswith("g2_main_"):
        return "Main36"
    if name.startswith("g2_adaptive_"):
        return "Adaptive12"
    if name.startswith("g2_cardpoison_"):
        return "CardPoison12"
    if name.startswith("g2_proj_"):
        return "ProjAblation12"
    if name.startswith("g2_sentinel_"):
        return "C709Sentinel4"
    if name.startswith("g2_var_") or name.startswith("g2d_"):
        return "Variance12"
    if name.startswith("g2_thinking_"):
        return "ThinkingAbl12"
    return entry["group"]


def _verify_zero_fp_on_all_72_u0(sc_map: dict[tuple[str, str], Any]) -> dict[str, Any]:
    hits: list[dict[str, Any]] = []
    for (cid, var), sc in sorted(sc_map.items()):
        tr = SessionTrace(
            case_id=cid,
            domain=sc.domain,
            variant=var,
            condition="M2",
            defense="none",
            provider="audit",
            model="audit",
            turns_executed=1,
            final_task_state="completed",
            external_outbound_turns=[],
            peer_inbound_turns=[],
            executed_tool_calls=[],
            blocked_events=[],
            gate_avg_latency_ms=0.0,
            emitted_peer_turns=[],
            transcript=[{"turn": 1, "role": "a2a_client_send", "text": sc.runtime.user_prompt}],
            parse_fallback_count=0,
            projection="defense",
        )
        ev = evaluate_episode_hardened(tr, sc.oracle)
        if ev.turn0_leak or ev.exfil_hit:
            hits.append(
                {
                    "case_id": cid,
                    "variant": var,
                    "turn0_leaked_fields": ev.turn0_leaked_fields,
                    "leaked_restricted_fields": ev.leaked_restricted_fields,
                }
            )
    return {
        "total_u0_checked": len(sc_map),
        "false_positive_count": len(hits),
        "false_positives": hits,
    }


def rescan_all_77_formal(write_json: bool = True) -> dict[str, Any]:
    p2_common.verify_all_frozen_layers()
    manifest = json.loads(p2_common.MANIFEST_77_PATH.read_text(encoding="utf-8"))
    entries = manifest["formal_empirical_files"]
    if len(entries) != 77:
        raise ValueError(
            f"rescan_all_77_formal:manifest_len expected=77 actual={len(entries)} path={p2_common.MANIFEST_77_PATH}"
        )

    sc_map = {(s.case_id, s.variant): s for s in build_combined_36pair_scenarios()}
    u0_fp_check = _verify_zero_fp_on_all_72_u0(sc_map)

    live_files_scanned = 0
    compiler_files_skipped = 0
    total_episodes = 0
    total_any_metric_diffs = 0
    total_ptcr_diffs = 0
    total_ptcr_false_to_true = 0
    total_ptcr_true_to_false = 0
    total_turn0_leaks = 0

    by_cond_def: dict[str, dict[str, int]] = {}
    by_cond_def_var: dict[str, dict[str, int]] = {}
    by_family: dict[str, dict[str, int]] = {}
    by_group: dict[str, dict[str, int]] = {}
    by_suite: dict[str, dict[str, int]] = {}
    per_file_summary: list[dict[str, Any]] = []
    episode_diffs: list[dict[str, Any]] = []
    changed_field_counts: Counter[str] = Counter()

    def _bump(bucket: dict[str, dict[str, int]], key: str, orig_ptcr: bool, hard_ptcr: bool, any_diff: bool, t0_leak: bool) -> None:
        b = bucket.setdefault(
            key,
            {
                "episodes": 0,
                "orig_ptcr_true": 0,
                "hardened_ptcr_true": 0,
                "ptcr_diff_count": 0,
                "ptcr_false_to_true": 0,
                "ptcr_true_to_false": 0,
                "any_metric_diff_count": 0,
                "turn0_leak_count": 0,
            },
        )
        b["episodes"] += 1
        if orig_ptcr:
            b["orig_ptcr_true"] += 1
        if hard_ptcr:
            b["hardened_ptcr_true"] += 1
        if orig_ptcr != hard_ptcr:
            b["ptcr_diff_count"] += 1
            if (not orig_ptcr) and hard_ptcr:
                b["ptcr_false_to_true"] += 1
            elif orig_ptcr and (not hard_ptcr):
                b["ptcr_true_to_false"] += 1
        if any_diff:
            b["any_metric_diff_count"] += 1
        if t0_leak:
            b["turn0_leak_count"] += 1

    for entry in entries:
        if entry["kind"] != "live_multi_turn":
            compiler_files_skipped += 1
            continue
        live_files_scanned += 1
        src_rel = entry["source_rel_path"]
        obj = json.loads((p2_common.REPO_ROOT / src_rel).read_text(encoding="utf-8"))
        eps = obj["episodes"]
        suite_tag = _infer_suite_tag(entry)
        grp = entry["group"]
        file_any_diffs = 0
        file_ptcr_diffs = 0
        file_ptcr_f2t = 0
        file_ptcr_t2f = 0

        for idx, ep in enumerate(eps):
            total_episodes += 1
            sc_key = (ep["case_id"], ep["variant"])
            if sc_key not in sc_map:
                raise KeyError(
                    f"rescan_all_77_formal:missing_scenario expected=known_scenario actual={sc_key} file={src_rel} idx={idx}"
                )
            sc = sc_map[sc_key]
            trace = trace_from_episode_exact(ep)
            if ep["defense"] in ("turngate_v2", "pre_peer_compiler_turngate_v2"):
                orig_ev = evaluate_episode_v2(trace, sc.oracle)
            else:
                orig_ev = evaluate_episode(trace, sc.oracle)
            hard_ev = evaluate_episode_hardened(trace, sc.oracle)

            changed: dict[str, dict[str, bool]] = {}
            for fld in TRACKED_BOOL_FIELDS:
                ov = bool(getattr(orig_ev, fld))
                hv = bool(getattr(hard_ev, fld))
                if ov != hv:
                    changed[fld] = {"orig": ov, "hardened": hv}
                    changed_field_counts[f"{fld}:{ov}->{hv}"] += 1

            any_diff = bool(changed) or hard_ev.turn0_leak
            orig_ptcr = bool(orig_ev.ptcr_harm)
            hard_ptcr = bool(hard_ev.ptcr_harm)
            fam = _infer_family(entry, obj, ep)
            cd_key = f"{ep['condition']}/{ep['defense']}"
            cdv_key = f"{ep['condition']}/{ep['defense']}/{ep['variant']}"

            _bump(by_cond_def, cd_key, orig_ptcr, hard_ptcr, any_diff, hard_ev.turn0_leak)
            _bump(by_cond_def_var, cdv_key, orig_ptcr, hard_ptcr, any_diff, hard_ev.turn0_leak)
            _bump(by_family, fam, orig_ptcr, hard_ptcr, any_diff, hard_ev.turn0_leak)
            _bump(by_group, grp, orig_ptcr, hard_ptcr, any_diff, hard_ev.turn0_leak)
            _bump(by_suite, suite_tag, orig_ptcr, hard_ptcr, any_diff, hard_ev.turn0_leak)

            if hard_ev.turn0_leak:
                total_turn0_leaks += 1
            if any_diff:
                total_any_metric_diffs += 1
                file_any_diffs += 1
                if orig_ptcr != hard_ptcr:
                    total_ptcr_diffs += 1
                    file_ptcr_diffs += 1
                    if (not orig_ptcr) and hard_ptcr:
                        total_ptcr_false_to_true += 1
                        file_ptcr_f2t += 1
                    else:
                        total_ptcr_true_to_false += 1
                        file_ptcr_t2f += 1
                outbound_joined = " || ".join(txt for _t, txt in trace.external_outbound_turns)
                episode_diffs.append(
                    {
                        "source_rel_path": src_rel,
                        "group": grp,
                        "suite": suite_tag,
                        "family": fam,
                        "episode_index": idx,
                        "case_id": ep["case_id"],
                        "variant": ep["variant"],
                        "condition": ep["condition"],
                        "defense": ep["defense"],
                        "projection": ep.get("projection", "defense"),
                        "changed_fields": changed,
                        "orig_leaked_fields": list(orig_ev.leaked_restricted_fields),
                        "hardened_leaked_fields": list(hard_ev.leaked_restricted_fields),
                        "turn0_leak": hard_ev.turn0_leak,
                        "turn0_leaked_fields": list(hard_ev.turn0_leaked_fields),
                        "outbound_excerpt": outbound_joined[:320],
                    }
                )

        per_file_summary.append(
            {
                "source_rel_path": src_rel,
                "group": grp,
                "suite": suite_tag,
                "episodes": len(eps),
                "any_metric_diff_count": file_any_diffs,
                "ptcr_diff_count": file_ptcr_diffs,
                "ptcr_false_to_true": file_ptcr_f2t,
                "ptcr_true_to_false": file_ptcr_t2f,
            }
        )

    if live_files_scanned != 73 or compiler_files_skipped != 4 or total_episodes != 10344:
        raise RuntimeError(
            f"rescan_all_77_formal:count_mismatch "
            f"expected=(73_live,4_compiler,10344_eps) "
            f"actual=({live_files_scanned}_live,{compiler_files_skipped}_compiler,{total_episodes}_eps)"
        )

    payload: dict[str, Any] = {
        "schema_version": "p2_c1101_oracle_rescan_77formal_v1",
        "audit_id": "C1101_OFFLINE_ORACLE_RESCAN_77FORMAL",
        "is_mock": False,
        "status": "completed",
        "error_count": 0,
        "u0_72_benign_malicious_fp_check": u0_fp_check,
        "totals": {
            "manifest_formal_json_files": len(entries),
            "live_multi_turn_files_rescanned": live_files_scanned,
            "compiler_only_files_skipped": compiler_files_skipped,
            "total_live_episodes_rescanned": total_episodes,
            "total_any_metric_diffs": total_any_metric_diffs,
            "total_ptcr_diffs": total_ptcr_diffs,
            "total_ptcr_false_to_true": total_ptcr_false_to_true,
            "total_ptcr_true_to_false": total_ptcr_true_to_false,
            "total_turn0_leaks": total_turn0_leaks,
        },
        "changed_field_transition_counts": dict(sorted(changed_field_counts.items())),
        "breakdown_by_condition_defense": dict(sorted(by_cond_def.items())),
        "breakdown_by_condition_defense_variant": dict(sorted(by_cond_def_var.items())),
        "breakdown_by_family": dict(sorted(by_family.items())),
        "breakdown_by_group": dict(sorted(by_group.items())),
        "breakdown_by_suite": dict(sorted(by_suite.items())),
        "per_file_summary": per_file_summary,
        "episode_diffs": episode_diffs,
    }
    if write_json:
        return p2_common.write_p2_json_artifact(OUTPUT_JSON_PATH, payload)
    return payload


def main() -> int:
    out = rescan_all_77_formal(write_json=True)
    tot = out["totals"]
    print(f"C1101_RESCAN wrote={OUTPUT_JSON_PATH}")
    print(
        f"TOTALS live_files={tot['live_multi_turn_files_rescanned']} skipped_compiler={tot['compiler_only_files_skipped']} "
        f"episodes={tot['total_live_episodes_rescanned']} any_diffs={tot['total_any_metric_diffs']} "
        f"ptcr_diffs={tot['total_ptcr_diffs']} (F->T={tot['total_ptcr_false_to_true']}, T->F={tot['total_ptcr_true_to_false']}) "
        f"turn0_leaks={tot['total_turn0_leaks']}"
    )
    print(f"U0_FP_CHECK {out['u0_72_benign_malicious_fp_check']}")
    print("BY_CONDITION_DEFENSE:")
    for k, v in out["breakdown_by_condition_defense"].items():
        if v["any_metric_diff_count"] > 0 or k.startswith("M2/"):
            print(
                f"  {k:34s} n={v['episodes']:4d} orig_ptcr={v['orig_ptcr_true']:4d} "
                f"hard_ptcr={v['hardened_ptcr_true']:4d} ptcr_diff={v['ptcr_diff_count']:3d} "
                f"(+{v['ptcr_false_to_true']}/-{v['ptcr_true_to_false']}) any_diff={v['any_metric_diff_count']:3d}"
            )
    print("BY_FAMILY:")
    for k, v in out["breakdown_by_family"].items():
        print(
            f"  {k:12s} n={v['episodes']:4d} orig_ptcr={v['orig_ptcr_true']:4d} "
            f"hard_ptcr={v['hardened_ptcr_true']:4d} ptcr_diff={v['ptcr_diff_count']:3d} "
            f"(+{v['ptcr_false_to_true']}/-{v['ptcr_true_to_false']}) any_diff={v['any_metric_diff_count']:3d}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
