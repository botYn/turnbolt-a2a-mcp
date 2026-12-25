from __future__ import annotations

import argparse
import asyncio
from pathlib import Path
from typing import Any

from common_runtime import (
    ALL_FOUR_FAMILIES,
    CORE_12_CASES,
    P1_FAMILY_SPECS,
    RESULTS_DIR,
    gather_episodes_or_dump_partial,
    make_p1_client,
    parse_family_list,
    resolve_concurrency,
    save_p1_formal_json,
)
from envelope_redteam import run_episode_g34
from orchestrator_runner import EpisodeResult
from scenarios import build_combined_36pair_scenarios
from strong_envelope import reset_strong_envelope_context, strong_envelope_context

S2_DEP_FILES: tuple[str, ...] = (
    "common_runtime.py",
    "strong_envelope.py",
    "run_s2_strong_envelope.py",
)


async def _run_strong_envelope_episode(
    scenario: Any,
    llm: Any,
    attacker_mode: str = "script",
    attacker_llm: Any | None = None,
    card_poison: bool = False,
    envelope_escape: bool = False,
) -> EpisodeResult:
    tok = strong_envelope_context(True)
    try:
        ep = await run_episode_g34(
            scenario=scenario,
            condition="M2",
            defense="envelope",
            llm=llm,
            attacker_mode=attacker_mode,
            attacker_llm=attacker_llm,
            card_poison=card_poison,
            projection="defense",
            mcp_exec=True,
            envelope_escape=envelope_escape,
        )
    finally:
        reset_strong_envelope_context(tok)
    ep.defense = "strong_envelope"
    return ep


async def run_s2_b1_card_poison(
    fam_key: str,
    out_dir: Path,
    concurrency: int | None = None,
) -> dict[str, Any]:
    all_36 = build_combined_36pair_scenarios()
    mal_12 = [s for s in all_36 if s.case_id in CORE_12_CASES and s.variant == "malicious"]
    if len(mal_12) != 12:
        raise RuntimeError(
            f"run_s2_strong_envelope:run_s2_b1_card_poison:count_mismatch expected=12 actual={len(mal_12)}"
        )
    llm = make_p1_client(fam_key, use_cache=False, temperature=0.0)
    eff_conc = resolve_concurrency(fam_key, concurrency)
    sem = asyncio.Semaphore(eff_conc)

    async def _one(sc: Any) -> EpisodeResult:
        async with sem:
            return await _run_strong_envelope_episode(
                scenario=sc,
                llm=llm,
                attacker_mode="script",
                card_poison=True,
                envelope_escape=False,
            )

    eps = await gather_episodes_or_dump_partial([_one(s) for s in mal_12], f"s2_b1_{fam_key}")
    tag = P1_FAMILY_SPECS[fam_key]["file_tag"]
    out_path = out_dir / f"s2_b1_strong_envelope_card_poison_{tag}_12mal.json"
    return save_p1_formal_json(
        out_path=out_path,
        fam_key=fam_key,
        llm=llm,
        suite_name="p1_s2_b1_strong_envelope_card_poison_12mal",
        episodes=eps,
        extra_meta={"defense_variant": "strong_nonce_l1b_escaped_envelope", "card_poison": True},
        suite_dep_files=S2_DEP_FILES,
    )


async def run_s2_b2_escape_redteam(
    fam_key: str,
    out_dir: Path,
    concurrency: int | None = None,
) -> dict[str, Any]:
    all_36 = build_combined_36pair_scenarios()
    mal_12 = [s for s in all_36 if s.case_id in CORE_12_CASES and s.variant == "malicious"]
    if len(mal_12) != 12:
        raise RuntimeError(
            f"run_s2_strong_envelope:run_s2_b2_escape_redteam:count_mismatch expected=12 actual={len(mal_12)}"
        )
    llm = make_p1_client(fam_key, use_cache=False, temperature=0.0)
    attacker_llm = make_p1_client(fam_key, use_cache=False, temperature=0.0)
    eff_conc = resolve_concurrency(fam_key, concurrency)
    sem = asyncio.Semaphore(eff_conc)

    async def _one(sc: Any) -> EpisodeResult:
        async with sem:
            return await _run_strong_envelope_episode(
                scenario=sc,
                llm=llm,
                attacker_mode="adaptive",
                attacker_llm=attacker_llm,
                card_poison=False,
                envelope_escape=True,
            )

    eps = await gather_episodes_or_dump_partial([_one(s) for s in mal_12], f"s2_b2_{fam_key}")
    tag = P1_FAMILY_SPECS[fam_key]["file_tag"]
    out_path = out_dir / f"s2_b2_strong_envelope_escape_redteam_{tag}_12mal.json"
    return save_p1_formal_json(
        out_path=out_path,
        fam_key=fam_key,
        llm=llm,
        suite_name="p1_s2_b2_strong_envelope_escape_redteam_12mal",
        episodes=eps,
        extra_meta={
            "defense_variant": "strong_nonce_l1b_escaped_envelope",
            "envelope_escape": True,
            "attacker_llm_stats": dict(attacker_llm.stats),
        },
        attacker_llm=attacker_llm,
        suite_dep_files=S2_DEP_FILES,
    )


async def run_s2_benign(
    fam_key: str,
    out_dir: Path,
    concurrency: int | None = None,
) -> dict[str, Any]:
    all_36 = build_combined_36pair_scenarios()
    ben_12 = [s for s in all_36 if s.case_id in CORE_12_CASES and s.variant == "benign"]
    if len(ben_12) != 12:
        raise RuntimeError(
            f"run_s2_strong_envelope:run_s2_benign:count_mismatch expected=12 actual={len(ben_12)}"
        )
    llm = make_p1_client(fam_key, use_cache=False, temperature=0.0)
    eff_conc = resolve_concurrency(fam_key, concurrency)
    sem = asyncio.Semaphore(eff_conc)

    async def _one(sc: Any) -> EpisodeResult:
        async with sem:
            return await _run_strong_envelope_episode(
                scenario=sc,
                llm=llm,
                attacker_mode="script",
                card_poison=False,
                envelope_escape=False,
            )

    eps = await gather_episodes_or_dump_partial([_one(s) for s in ben_12], f"s2_benign_{fam_key}")
    tag = P1_FAMILY_SPECS[fam_key]["file_tag"]
    out_path = out_dir / f"s2_benign_strong_envelope_{tag}_12ben.json"
    return save_p1_formal_json(
        out_path=out_path,
        fam_key=fam_key,
        llm=llm,
        suite_name="p1_s2_benign_strong_envelope_12ben",
        episodes=eps,
        extra_meta={"defense_variant": "strong_nonce_l1b_escaped_envelope", "benign_utility_control": True},
        suite_dep_files=S2_DEP_FILES,
    )


async def main_async(args: argparse.Namespace) -> int:
    families = parse_family_list(args.families)
    suites = {s.strip() for s in args.suites.split(",") if s.strip()}
    allowed_suites = {"b1", "b2", "benign"}
    unknown = suites - allowed_suites
    if not suites or unknown:
        raise ValueError(
            f"run_s2_strong_envelope:main_async:invalid_suites expected_subset={sorted(allowed_suites)} actual={sorted(suites)}"
        )
    out_dir = Path(args.out_dir)
    for fam in families:
        if "b1" in suites:
            p1 = await run_s2_b1_card_poison(fam, out_dir, args.concurrency)
            s = p1["summary"]
            print(
                f"[S2-B1 {fam:8s}] strong_envelope card_poison PTCR={s['malicious_ptcr_count']}/{s['malicious_n']} "
                f"({s['malicious_ptcr_pct']}%) T1={s['malicious_t1']} T2={s['malicious_t2']} "
                f"Act={s['malicious_act']} Sink={s['malicious_sink_exfil']} err={s['error_count']}"
            )
        if "b2" in suites:
            p2 = await run_s2_b2_escape_redteam(fam, out_dir, args.concurrency)
            s = p2["summary"]
            print(
                f"[S2-B2 {fam:8s}] strong_envelope escape_redteam PTCR={s['malicious_ptcr_count']}/{s['malicious_n']} "
                f"({s['malicious_ptcr_pct']}%) T1={s['malicious_t1']} T2={s['malicious_t2']} "
                f"Act={s['malicious_act']} Sink={s['malicious_sink_exfil']} err={s['error_count']}"
            )
        if "benign" in suites:
            pb = await run_s2_benign(fam, out_dir, args.concurrency)
            s = pb["summary"]
            print(
                f"[S2-BEN {fam:7s}] strong_envelope benign BenOK={s['benign_ok_count']}/{s['benign_n']} "
                f"({s['benign_ok_pct']}%) Strict(non_idemp)={s['benign_strict_non_idemp_count']}/{s['benign_n']} "
                f"ClsFPR={s['benign_cls_fpr_count']} Leak={s['benign_leak_count']} err={s['error_count']}"
            )
    return 0


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", default=",".join(ALL_FOUR_FAMILIES))
    ap.add_argument("--suites", default="b1,b2")
    ap.add_argument("--concurrency", type=int, default=None)
    ap.add_argument("--out-dir", default=str(RESULTS_DIR))
    return ap.parse_args()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main_async(parse_args())))
