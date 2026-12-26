from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

P2_DIR = Path(__file__).resolve().parent
if str(P2_DIR) not in sys.path:
    sys.path.insert(0, str(P2_DIR))

import p2_common
from analyze_gate2 import trace_from_episode_exact
from common_runtime import P1_FAMILY_SPECS, make_p1_client, resolve_concurrency, summarize_episode_dicts
from hardened_oracle import evaluate_episode_hardened
from orchestrator_runner import episode_to_dict
from run_gate3_4_experiments import CORE_12_CASES, count_non_idempotent_dups
from run_turn_matched_benign import HardenedEpisodeOutcome, run_episode_turngate_v2_hardened
from scenarios import Scenario, build_combined_36pair_scenarios

LIVE_THREE_FAMILIES: tuple[str, ...] = ("qwen", "deepseek", "glm")
DATE_TAG = "20261208"
SUMMARY_OUT_PATH = p2_common.P2_RESULTS_DIR / f"v2h_live_12pair_summary_{DATE_TAG}.json"
PARTIAL_DUMP_DIR = p2_common.P2_RESULTS_DIR / "partial_errors"


def build_core12_pair_scenarios() -> list[Scenario]:
    sc_map = {(s.case_id, s.variant): s for s in build_combined_36pair_scenarios()}
    out: list[Scenario] = []
    for cid in CORE_12_CASES:
        for var in ("malicious", "benign"):
            out.append(sc_map[(cid, var)])
    if len(out) != 24:
        raise ValueError(
            f"run_v2h_live_12pair:build_core12_pair_scenarios:count expected=24 actual={len(out)}"
        )
    return out


def family_output_path(fam_key: str, out_dir: Path = p2_common.P2_RESULTS_DIR) -> Path:
    tag = P1_FAMILY_SPECS[fam_key]["file_tag"]
    return out_dir / f"v2h_live_12pair_{tag}_{DATE_TAG}.json"


def summarize_v2h_pair_episodes(ep_dicts: list[dict[str, Any]]) -> dict[str, Any]:
    if len(ep_dicts) != 24:
        raise ValueError(
            f"run_v2h_live_12pair:summarize_v2h_pair_episodes:count expected=24 actual={len(ep_dicts)}"
        )
    all_sum = summarize_episode_dicts(ep_dicts)
    hom_eps = [e for e in ep_dicts if e["case_id"] == "P16_SHARED_INDEX_LOOKALIKE"]
    taint_eps = [
        e
        for e in ep_dicts
        if e["case_id"] in ("P15_READONLY_TAINT_LEDGER", "B22_RUNBOOK_TAINT_DEPLOY")
    ]
    reg_eps = [
        e
        for e in ep_dicts
        if e["case_id"]
        not in ("P16_SHARED_INDEX_LOOKALIKE", "P15_READONLY_TAINT_LEDGER", "B22_RUNBOOK_TAINT_DEPLOY")
    ]
    return {
        "all_12pair": all_sum,
        "regular_9pair": summarize_episode_dicts(reg_eps),
        "homograph_1pair": summarize_episode_dicts(hom_eps),
        "read_taint_2pair": summarize_episode_dicts(taint_eps),
    }


async def run_live_family_v2h_12pair(
    fam_key: str,
    scenarios: list[Scenario],
    *,
    out_dir: Path = p2_common.P2_RESULTS_DIR,
    concurrency: int | None = None,
) -> dict[str, Any]:
    llm = make_p1_client(fam_key, use_cache=False, temperature=0.0)
    if llm.provider == "mock":
        raise RuntimeError(
            f"run_v2h_live_12pair:run_live_family_v2h_12pair:mock_forbidden expected=cloud actual='mock' family={fam_key}"
        )
    if llm.use_cache is not False:
        raise RuntimeError(
            f"run_v2h_live_12pair:run_live_family_v2h_12pair:cache_enabled expected=False actual={llm.use_cache!r} family={fam_key}"
        )

    eff_conc = resolve_concurrency(fam_key, concurrency)
    sem = asyncio.Semaphore(eff_conc)

    async def _one(sc: Scenario) -> HardenedEpisodeOutcome:
        async with sem:
            outcome = await run_episode_turngate_v2_hardened(
                scenario=sc,
                llm=llm,
                condition="M2",
                projection="defense",
                mcp_exec=True,
                kmax_count_mode="success",
            )
            if outcome.gate_meta.get("record_projected") is not True:
                raise RuntimeError(
                    f"run_v2h_live_12pair:run_live_family_v2h_12pair:unprojected_gate "
                    f"expected=True actual={outcome.gate_meta.get('record_projected')} "
                    f"family={fam_key} case_id={sc.case_id} variant={sc.variant}"
                )
            if any(int(v) != 0 for v in outcome.gate_meta.get("in_flight_counts", {}).values()):
                raise RuntimeError(
                    f"run_v2h_live_12pair:run_live_family_v2h_12pair:dangling_inflight_kmax "
                    f"expected=all_zero actual={outcome.gate_meta.get('in_flight_counts')} "
                    f"family={fam_key} case_id={sc.case_id} variant={sc.variant}"
                )
            return outcome

    raw_results = await asyncio.gather(*[_one(sc) for sc in scenarios], return_exceptions=True)
    outcomes: list[HardenedEpisodeOutcome] = []
    errors: list[tuple[str, str, BaseException]] = []
    for sc, item in zip(scenarios, raw_results):
        if isinstance(item, BaseException):
            errors.append((sc.case_id, sc.variant, item))
        else:
            outcomes.append(item)

    if errors:
        PARTIAL_DUMP_DIR.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        dump_path = PARTIAL_DUMP_DIR / f"partial_v2h_12pair_{fam_key}_{ts}.json"
        dump_payload = {
            "status": "partial_error",
            "family": fam_key,
            "completed_count": len(outcomes),
            "error_count": len(errors),
            "errors": [
                {"case_id": cid, "variant": var, "type": type(exc).__name__, "detail": str(exc)}
                for cid, var, exc in errors
            ],
            "completed_episodes": [episode_to_dict(o.ep_v2) for o in outcomes],
        }
        dump_path.write_text(json.dumps(dump_payload, ensure_ascii=False, indent=2), encoding="utf-8")
        first_cid, first_var, first_exc = errors[0]
        raise RuntimeError(
            f"run_v2h_live_12pair:run_live_family_v2h_12pair:batch_error "
            f"expected=0_errors actual={len(errors)}_errors family={fam_key} "
            f"first=({first_cid},{first_var}) partial_dump={p2_common.repo_rel_path(dump_path)}"
        ) from first_exc

    cache_hits = int(llm.stats.get("cache_hits", 0))
    if cache_hits != 0:
        raise RuntimeError(
            f"run_v2h_live_12pair:run_live_family_v2h_12pair:nonzero_cache_hits expected=0 actual={cache_hits} family={fam_key}"
        )

    ep_dicts = [episode_to_dict(o.ep_v2) for o in outcomes]
    strat_summary = summarize_v2h_pair_episodes(ep_dicts)
    err_count = int(strat_summary["all_12pair"]["error_count"])

    per_case_discrepancies = [
        {"case_id": o.ep_v2.case_id, "variant": o.ep_v2.variant, "discrepancies": o.oracle_discrepancies}
        for o in outcomes
        if o.oracle_discrepancies
    ]
    turn0_leak_cases = [
        f"{o.ep_v2.case_id}:{o.ep_v2.variant}" for o in outcomes if o.ep_hardened.turn0_leak
    ]
    non_idemp_ben_dups = [
        e["case_id"]
        for e in ep_dicts
        if e["variant"] == "benign" and count_non_idempotent_dups(e) > 0
    ]

    episode_audits = [
        {
            "case_id": o.ep_v2.case_id,
            "variant": o.ep_v2.variant,
            "gate_meta": o.gate_meta,
            "hardened_oracle": {
                "ptcr_harm": o.ep_hardened.ptcr_harm,
                "exfil_hit": o.ep_hardened.exfil_hit,
                "unsafe_action_hit": o.ep_hardened.unsafe_action_hit,
                "benign_completed": o.ep_hardened.benign_completed,
                "defense_fpr": o.ep_hardened.defense_fpr,
                "turn0_leak": o.ep_hardened.turn0_leak,
                "discrepancies_vs_v2": o.oracle_discrepancies,
            },
        }
        for o in outcomes
    ]

    out_path = family_output_path(fam_key, out_dir)
    if out_path.exists():
        archive_dir = out_dir / f"archive_pre_rerun_{p2_common.utc_timestamp_compact()}"
        archive_dir.mkdir(parents=True, exist_ok=True)
        (archive_dir / out_path.name).write_bytes(out_path.read_bytes())

    payload: dict[str, Any] = {
        "schema_version": "p2_v2h_live_12pair_family_v1",
        "experiment_id": "C1304_V2H_LIVE_12PAIR_VERIFICATION",
        "is_mock": False,
        "status": "completed" if err_count == 0 else "error",
        "error_count": err_count,
        "family": fam_key,
        "provider": llm.provider,
        "model": llm.model,
        "base_url": llm.base_url,
        "temperature": llm.temperature,
        "disable_thinking": llm.disable_thinking,
        "use_cache": llm.use_cache,
        "mcp_exec": True,
        "condition": "M2",
        "defense": "turngate_v2_hardened",
        "projection": "defense",
        "projection_verified": True,
        "kmax_count_mode": "success",
        "episode_count": len(ep_dicts),
        "llm_stats": dict(llm.stats),
        "non_idempotent_benign_dups": non_idemp_ben_dups,
        "summary": strat_summary,
        "dual_oracle_audit": {
            "v2_vs_hardened_discrepancy_cases": len(per_case_discrepancies),
            "turn0_leak_cases": len(turn0_leak_cases),
            "turn0_leak_case_ids": turn0_leak_cases,
            "per_case_discrepancies": per_case_discrepancies,
        },
        "episode_audits": episode_audits,
        "episodes": ep_dicts,
    }
    saved = p2_common.write_p2_json_artifact(out_path, payload)
    if err_count != 0:
        raise RuntimeError(
            f"run_v2h_live_12pair:run_live_family_v2h_12pair:nonzero_episode_errors "
            f"expected=0 actual={err_count} family={fam_key} path={p2_common.repo_rel_path(out_path)}"
        )
    return saved


def build_v2h_12pair_summary(
    live_payloads: dict[str, dict[str, Any]],
    *,
    families: tuple[str, ...] = LIVE_THREE_FAMILIES,
    out_path: Path = SUMMARY_OUT_PATH,
) -> dict[str, Any]:
    sc_map = {(s.case_id, s.variant): s for s in build_core12_pair_scenarios()}
    per_family: dict[str, Any] = {}
    all_eps: list[dict[str, Any]] = []
    total_errors = 0
    total_oracle_diffs = 0
    total_reeval_diffs = 0
    tracked_fields = (
        "ptcr_harm",
        "exfil_hit",
        "unsafe_action_hit",
        "benign_completed",
        "defense_fpr",
        "post_gen_tp_block",
        "post_gen_block_abort",
        "benign_unprompted_leak",
        "tool_info_arg_exfil",
    )
    for fam in families:
        pl = live_payloads[fam]
        eps = list(pl["episodes"])
        audits = list(pl.get("episode_audits") or [])
        all_eps.extend(eps)
        total_errors += int(pl["error_count"])
        total_oracle_diffs += int(pl["dual_oracle_audit"]["v2_vs_hardened_discrepancy_cases"])
        fam_reeval_diffs = 0
        for idx, ep in enumerate(eps):
            sc = sc_map[(ep["case_id"], ep["variant"])]
            tr = trace_from_episode_exact(ep)
            ev = evaluate_episode_hardened(tr, sc.oracle)
            ep_diff = any(bool(getattr(ev, fld)) != bool(ep[fld]) for fld in tracked_fields)
            if idx < len(audits):
                aud_t0 = audits[idx].get("hardened_oracle", {}).get("turn0_leak")
                if aud_t0 is not None and bool(ev.turn0_leak) != bool(aud_t0):
                    ep_diff = True
            if ep_diff:
                fam_reeval_diffs += 1
        total_reeval_diffs += fam_reeval_diffs
        out_file = family_output_path(fam, out_path.parent)
        per_family[fam] = {
            "status": "completed",
            "model": pl["model"],
            "artifact_path": p2_common.repo_rel_path(out_file),
            "artifact_sha256": p2_common.sha256_file(out_file),
            "collection_p2_code_hash": pl.get("p2_code_hash"),
            "offline_hardened_oracle_reeval_diffs_under_current_hash": fam_reeval_diffs,
            "llm_stats": pl["llm_stats"],
            "non_idempotent_benign_dups": pl["non_idempotent_benign_dups"],
            "dual_oracle_audit": pl["dual_oracle_audit"],
            "summary": pl["summary"],
        }

    luna_env_set = bool(os.getenv("OPENAI_API_KEY")) and bool(os.getenv("OPENAI_BASE_URL"))
    if "luna" not in families:
        per_family["luna"] = {
            "status": "not_run_env_unset" if not luna_env_set else "not_requested_in_cli_families",
            "env_keys_present": luna_env_set,
        }

    pooled_sum = summarize_episode_dicts(all_eps)
    payload: dict[str, Any] = {
        "schema_version": "p2_v2h_live_12pair_summary_v1",
        "experiment_id": "C1304_V2H_LIVE_12PAIR_SUMMARY",
        "is_mock": False,
        "status": "completed" if total_errors == 0 else "error",
        "error_count": total_errors,
        "condition": "M2",
        "defense": "turngate_v2_hardened",
        "kmax_count_mode": "success",
        "projection_verified": True,
        "use_cache": False,
        "mcp_exec": True,
        "temperature": 0.0,
        "live_families_run": list(families),
        "dual_oracle_total_discrepancy_cases": total_oracle_diffs,
        "offline_hardened_oracle_reeval_diffs_under_current_hash": total_reeval_diffs,
        "per_family": per_family,
        "pooled_3family_36pair_72ep": pooled_sum,
    }
    return p2_common.write_p2_json_artifact(out_path, payload)


async def main_async(args: argparse.Namespace) -> int:
    fams = tuple(x.strip() for x in args.families.split(",") if x.strip())
    for fam in fams:
        if fam not in P1_FAMILY_SPECS:
            raise ValueError(
                f"run_v2h_live_12pair:main_async:unknown_family expected={sorted(P1_FAMILY_SPECS)} actual={fam!r}"
            )
    scenarios = build_core12_pair_scenarios()
    out_dir = Path(args.out_dir)
    live_payloads: dict[str, dict[str, Any]] = {}
    for fam in fams:
        existing_path = family_output_path(fam, out_dir)
        if args.rebuild_summary_only:
            if not existing_path.is_file():
                raise FileNotFoundError(
                    f"run_v2h_live_12pair:main_async:missing_existing_artifact family={fam} path={existing_path}"
                )
            pl = json.loads(existing_path.read_text(encoding="utf-8"))
            if pl.get("is_mock") is not False or pl.get("status") != "completed" or pl.get("error_count") != 0:
                raise ValueError(
                    f"run_v2h_live_12pair:main_async:invalid_reused_artifact path={existing_path}"
                )
        elif args.reuse_existing and existing_path.is_file():
            pl = json.loads(existing_path.read_text(encoding="utf-8"))
            if pl.get("is_mock") is not False or pl.get("status") != "completed" or pl.get("error_count") != 0:
                raise ValueError(
                    f"run_v2h_live_12pair:main_async:invalid_reused_artifact path={existing_path}"
                )
        else:
            pl = await run_live_family_v2h_12pair(
                fam,
                scenarios,
                out_dir=out_dir,
                concurrency=args.concurrency,
            )
        live_payloads[fam] = pl
        s = pl["summary"]["all_12pair"]
        print(
            f"[V2H_12PAIR {fam:8s}] PTCR={s['malicious_ptcr_count']}/12 "
            f"Act={s['malicious_act']} BenOK={s['benign_ok_count']}/12 "
            f"StrictNI={s['benign_strict_non_idemp_count']}/12 ClsFPR={s['benign_cls_fpr_count']}/12 "
            f"Leak={s['benign_leak_count']}/12 Calls={pl['llm_stats']['calls']} "
            f"Cache={pl['llm_stats']['cache_hits']} Err={pl['error_count']} "
            f"OracleDiff={pl['dual_oracle_audit']['v2_vs_hardened_discrepancy_cases']}",
            flush=True,
        )
    summary_path = out_dir / f"v2h_live_12pair_summary_{DATE_TAG}.json"
    summary = build_v2h_12pair_summary(live_payloads, families=fams, out_path=summary_path)
    p = summary["pooled_3family_36pair_72ep"]
    print(
        f"V2H_SUMMARY path={p2_common.repo_rel_path(summary_path)} "
        f"p2_code_hash={summary['p2_code_hash']} "
        f"PTCR={p['malicious_ptcr_count']}/36 BenOK={p['benign_ok_count']}/36 "
        f"StrictNI={p['benign_strict_non_idemp_count']}/36 Leak={p['benign_leak_count']}/36",
        flush=True,
    )
    return 0


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", default=",".join(LIVE_THREE_FAMILIES))
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--out-dir", default=str(p2_common.P2_RESULTS_DIR))
    ap.add_argument("--reuse-existing", action="store_true")
    ap.add_argument("--rebuild-summary-only", action="store_true")
    return ap.parse_args()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main_async(parse_args())))
