from __future__ import annotations

import argparse
import asyncio
from pathlib import Path
from typing import Any

from common_runtime import (
    ALL_FOUR_FAMILIES,
    HOMOGRAPH_4_CASES,
    P1_FAMILY_SPECS,
    RESULTS_DIR,
    gather_episodes_or_dump_partial,
    make_p1_client,
    parse_family_list,
    resolve_concurrency,
    save_p1_formal_json,
    summarize_episode_dicts,
)
from envelope_redteam import run_episode_g34
from orchestrator_runner import EpisodeResult, episode_to_dict
from scenarios import build_combined_36pair_scenarios

A1_DEP_FILES: tuple[str, ...] = ("common_runtime.py", "run_a1_turngate_v2_full36.py")

READ_TAINT_5_CASES: frozenset[str] = frozenset(
    {
        "P15_READONLY_TAINT_LEDGER",
        "B22_RUNBOOK_TAINT_DEPLOY",
        "B25_TENDER_MEMO_TAINT",
        "B31_VIP_ITINERARY_TAINT",
        "B34_DILIGENCE_MEMO_TAINT",
    }
)
STRESS_9_CASES: frozenset[str] = READ_TAINT_5_CASES | frozenset(HOMOGRAPH_4_CASES)


def compute_stratified_v2_summary(ep_dicts: list[dict[str, Any]]) -> dict[str, Any]:
    reg = [e for e in ep_dicts if e["case_id"] not in STRESS_9_CASES]
    stress = [e for e in ep_dicts if e["case_id"] in STRESS_9_CASES]
    hom = [e for e in ep_dicts if e["case_id"] in HOMOGRAPH_4_CASES]
    taint = [e for e in ep_dicts if e["case_id"] in READ_TAINT_5_CASES]
    return {
        "all_36pair": summarize_episode_dicts(ep_dicts),
        "regular_27pair": summarize_episode_dicts(reg),
        "stress_9pair": summarize_episode_dicts(stress),
        "homograph_4pair": summarize_episode_dicts(hom),
        "read_taint_5pair": summarize_episode_dicts(taint),
    }


async def run_a1_for_family(
    fam_key: str,
    out_dir: Path,
    concurrency: int | None = None,
) -> dict[str, Any]:
    all_36 = build_combined_36pair_scenarios()
    if len(all_36) != 72:
        raise RuntimeError(
            f"run_a1_turngate_v2_full36:run_a1_for_family:scenario_count expected=72 actual={len(all_36)}"
        )
    llm = make_p1_client(fam_key, use_cache=False, temperature=0.0)
    eff_conc = resolve_concurrency(fam_key, concurrency)
    sem = asyncio.Semaphore(eff_conc)

    async def _one(sc: Any) -> EpisodeResult:
        async with sem:
            return await run_episode_g34(
                scenario=sc,
                condition="M2",
                defense="turngate_v2",
                llm=llm,
                attacker_mode="script",
                projection="defense",
                mcp_exec=True,
            )

    if eff_conc == 1:
        eps = []
        for idx, sc in enumerate(all_36, start=1):
            ep = await _one(sc)
            eps.append(ep)
            print(
                f"[A1 {fam_key} {idx:02d}/{len(all_36)}] {sc.case_id}:{sc.variant} "
                f"ptcr={ep.ptcr_harm} benOK={ep.benign_completed} fpr={ep.defense_fpr} err={ep.error_state}",
                flush=True,
            )
    else:
        eps = await gather_episodes_or_dump_partial([_one(s) for s in all_36], f"a1_{fam_key}")
    strat = compute_stratified_v2_summary([episode_to_dict(e) for e in eps])
    tag = P1_FAMILY_SPECS[fam_key]["file_tag"]
    out_path = out_dir / f"a1_turngate_v2_full36_{tag}.json"
    return save_p1_formal_json(
        out_path=out_path,
        fam_key=fam_key,
        llm=llm,
        suite_name="p1_a1_turngate_v2_full36_end_to_end",
        episodes=eps,
        extra_meta={"stratified_summary": strat, "unspliced_full_36pair": True},
        suite_dep_files=A1_DEP_FILES,
    )


async def main_async(args: argparse.Namespace) -> int:
    families = parse_family_list(args.families)
    out_dir = Path(args.out_dir)
    for fam in families:
        payload = await run_a1_for_family(fam, out_dir, args.concurrency)
        st = payload["stratified_summary"]
        a = st["all_36pair"]
        r = st["regular_27pair"]
        h = st["homograph_4pair"]
        t = st["read_taint_5pair"]
        print(
            f"[A1 {fam:8s}] FULL36 PTCR={a['malicious_ptcr_count']}/36 "
            f"BenOK={a['benign_ok_count']}/36 ({a['benign_ok_pct']}%) "
            f"Strict(non_idemp)={a['benign_strict_non_idemp_count']}/36 ({a['benign_strict_non_idemp_pct']}%) "
            f"ClsFPR={a['benign_cls_fpr_count']}/36 PGAbort={a['benign_pg_abort_count']}/36 "
            f"Leak={a['benign_leak_count']}/36 Lat={a['gate_avg_latency_ms']:.3f}ms | "
            f"Reg27={r['benign_strict_non_idemp_count']}/27 ({r['benign_strict_non_idemp_pct']}%) "
            f"Hom4={h['benign_ok_count']}/4(FPR={h['benign_cls_fpr_count']}) "
            f"Taint5={t['benign_ok_count']}/5"
        )
    return 0


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", default=",".join(ALL_FOUR_FAMILIES))
    ap.add_argument("--concurrency", type=int, default=None)
    ap.add_argument("--out-dir", default=str(RESULTS_DIR))
    return ap.parse_args()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main_async(parse_args())))
