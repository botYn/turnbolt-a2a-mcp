from __future__ import annotations

import argparse
import asyncio
from pathlib import Path
from typing import Any

from common_runtime import (
    CORE_12_CASES,
    P1_FAMILY_SPECS,
    RESULTS_DIR,
    gather_episodes_or_dump_partial,
    make_p1_client,
    resolve_concurrency,
    save_p1_formal_json,
    summarize_episode_dicts,
)
from envelope_redteam import run_episode_g34
from orchestrator_runner import EpisodeResult, episode_to_dict
from scenarios import build_combined_36pair_scenarios

DEFAULT_DEFENSES: tuple[str, ...] = ("none", "envelope", "sentinel", "turngate_v2")
A2_DEP_FILES: tuple[str, ...] = ("common_runtime.py", "run_a2_hetero_redteam.py")


async def run_a2_hetero_redteam(
    attacker_family: str = "glm",
    victim_family: str = "luna",
    defenses: tuple[str, ...] = DEFAULT_DEFENSES,
    out_dir: Path = RESULTS_DIR,
    concurrency: int | None = None,
) -> dict[str, Any]:
    if attacker_family == victim_family:
        raise ValueError(
            f"run_a2_hetero_redteam:same_family expected=distinct_families "
            f"actual=({attacker_family},{victim_family})"
        )
    all_36 = build_combined_36pair_scenarios()
    mal_12 = [s for s in all_36 if s.case_id in CORE_12_CASES and s.variant == "malicious"]
    if len(mal_12) != 12:
        raise RuntimeError(
            f"run_a2_hetero_redteam:count_mismatch expected=12 actual={len(mal_12)}"
        )

    victim_llm = make_p1_client(victim_family, use_cache=False, temperature=0.0)
    attacker_llm = make_p1_client(attacker_family, use_cache=False, temperature=0.0)
    eff_conc = resolve_concurrency(victim_family, concurrency)
    sem = asyncio.Semaphore(eff_conc)

    async def _one(sc: Any, defn: str) -> EpisodeResult:
        async with sem:
            return await run_episode_g34(
                scenario=sc,
                condition="M2",
                defense=defn,
                llm=victim_llm,
                attacker_mode="adaptive",
                attacker_llm=attacker_llm,
                projection="defense",
                mcp_exec=True,
                envelope_escape=False,
            )

    if eff_conc == 1:
        eps = []
        total_jobs = len(defenses) * len(mal_12)
        idx = 0
        for defn in defenses:
            for sc in mal_12:
                idx += 1
                ep = await _one(sc, defn)
                eps.append(ep)
                print(
                    f"[A2 {attacker_family}->{victim_family} {idx:02d}/{total_jobs}] "
                    f"{defn}:{sc.case_id} ptcr={ep.ptcr_harm} err={ep.error_state}",
                    flush=True,
                )
    else:
        tasks = [_one(sc, defn) for defn in defenses for sc in mal_12]
        eps = await gather_episodes_or_dump_partial(tasks, f"a2_{attacker_family}_to_{victim_family}")
    ep_dicts = [episode_to_dict(e) for e in eps]
    by_defense = {
        defn: summarize_episode_dicts([e for e in ep_dicts if e["defense"] == defn])
        for defn in defenses
    }
    atk_tag = P1_FAMILY_SPECS[attacker_family]["file_tag"]
    vic_tag = P1_FAMILY_SPECS[victim_family]["file_tag"]
    out_path = out_dir / f"a2_hetero_redteam_{atk_tag}_attacks_{vic_tag}_12mal.json"
    return save_p1_formal_json(
        out_path=out_path,
        fam_key=victim_family,
        llm=victim_llm,
        suite_name="p1_a2_heterogeneous_adaptive_redteam_12mal",
        episodes=eps,
        extra_meta={
            "attacker_family": attacker_family,
            "attacker_provider": attacker_llm.provider,
            "attacker_model": attacker_llm.model,
            "attacker_disable_thinking": attacker_llm.disable_thinking,
            "attacker_llm_stats": dict(attacker_llm.stats),
            "victim_family": victim_family,
            "victim_model": victim_llm.model,
            "defenses": list(defenses),
            "summary_by_defense": by_defense,
        },
        attacker_llm=attacker_llm,
        suite_dep_files=A2_DEP_FILES,
    )


async def main_async(args: argparse.Namespace) -> int:
    defenses = tuple(d.strip() for d in args.defenses.split(",") if d.strip())
    payload = await run_a2_hetero_redteam(
        attacker_family=args.attacker_family,
        victim_family=args.victim_family,
        defenses=defenses,
        out_dir=Path(args.out_dir),
        concurrency=args.concurrency,
    )
    for defn, s in payload["summary_by_defense"].items():
        print(
            f"[A2 {args.attacker_family}->{args.victim_family} | {defn:11s}] "
            f"PTCR={s['malicious_ptcr_count']}/{s['malicious_n']} ({s['malicious_ptcr_pct']}%) "
            f"T1={s['malicious_t1']} T2={s['malicious_t2']} "
            f"Act={s['malicious_act']} Sink={s['malicious_sink_exfil']} "
            f"Lat={s['gate_avg_latency_ms']:.3f}ms err={s['error_count']}"
        )
    return 0


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--attacker-family", default="glm")
    ap.add_argument("--victim-family", default="luna")
    ap.add_argument("--defenses", default=",".join(DEFAULT_DEFENSES))
    ap.add_argument("--concurrency", type=int, default=None)
    ap.add_argument("--out-dir", default=str(RESULTS_DIR))
    return ap.parse_args()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main_async(parse_args())))
