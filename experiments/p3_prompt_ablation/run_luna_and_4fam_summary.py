from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import random
import sys
import threading
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
from dotenv import dotenv_values
from openai import APIConnectionError, APIStatusError, AuthenticationError, RateLimitError

P3_DIR = Path(__file__).resolve().parent
REPO_ROOT = P3_DIR.parents[1]
PILOT_ROOT = REPO_ROOT / "experiments" / "phase1_pilot"
GATE34_DIR = PILOT_ROOT / "gate3_4"
P1_EXT_DIR = REPO_ROOT / "experiments" / "p1_extensions"
P2_DIR = REPO_ROOT / "experiments" / "p2_hardening"
RESULTS_DIR = P3_DIR / "results"
CACHE_DIR = P3_DIR / "cache"

for _p in (PILOT_ROOT, GATE34_DIR, P1_EXT_DIR, P2_DIR, P3_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from analyze_equal_prompt import (
    analyze_arm_episodes,
    decompose_orig_vs_equal,
    exact_mcnemar_right_and_two,
    summarize_pooled,
)
from audit_premature_turn1_exec import MUTATING_TOOLS
from equal_prompt_runner import (
    EQUAL_SYSTEM_PROMPT_INTRO,
    EQUAL_SYSTEM_PROMPT_INTRO_SHA256,
    VALID_CONDITIONS,
    load_core_12_malicious_scenarios,
    run_equal_prompt_episode,
)
from llm_client import CachedLLMClient
import run_pilot
from run_gate3_4_experiments import CORE_12_CASES
from scenarios import Scenario, build_combined_36pair_scenarios

ALL_FOUR_FAMILIES: tuple[str, ...] = ("qwen", "deepseek", "glm", "luna")
THREE_CORE_FAMILIES: tuple[str, ...] = ("qwen", "deepseek", "glm")
BOOT_SEED = 20261213
BOOT_REPS = 10000

LUNA_MODEL = "codex/gpt-6-luna"
LUNA_REASONING_EFFORT = "high"
LUNA_RAW_OUT = RESULTS_DIR / "equal_prompt_luna_12pair_20261216.json"
SUMMARY_4FAM_OUT = RESULTS_DIR / "equal_prompt_4fam_summary_20261216.json"
LUNA_REF_ENDPOINT_JSON = P1_EXT_DIR / "results" / "a1_turngate_v2_full36_luna_think.json"

EQUAL_FILES: dict[str, Path] = {
    "qwen": RESULTS_DIR / "equal_prompt_12pair_qwen_20261214.json",
    "deepseek": RESULTS_DIR / "equal_prompt_12pair_deepseek_20261214.json",
    "glm": RESULTS_DIR / "equal_prompt_12pair_glm52_20261214.json",
    "luna": LUNA_RAW_OUT,
}

MAIN36_FILES: dict[str, Path] = {
    "qwen": REPO_ROOT / "experiments" / "verified_final_data" / "01_main_matrix_36pair" / "g2_main_mcp_qwen_36pair.json",
    "deepseek": REPO_ROOT / "experiments" / "verified_final_data" / "01_main_matrix_36pair" / "g2_main_mcp_deepseek_36pair.json",
    "glm": REPO_ROOT / "experiments" / "verified_final_data" / "01_main_matrix_36pair" / "g2_main_mcp_glm52_36pair.json",
    "luna": REPO_ROOT / "experiments" / "verified_final_data" / "13_luna_4th_family_core_and_gate3_4" / "gate3_3_core" / "g2_main_mcp_luna_think_36pair.json",
}

_LUNA_LOCK = threading.Lock()
_LUNA_LAST_AT = [0.0]


def _resolve_luna_credentials() -> tuple[str, str]:
    env_path = PILOT_ROOT / ".env"
    env_vals = dotenv_values(env_path) if env_path.is_file() else {}
    api_key = (
        os.getenv("OPENAI_API_KEY")
        or str(env_vals.get("OPENAI_API_KEY") or "")
        or str(env_vals.get("api_key") or "")
    ).strip()
    if not api_key:
        raise RuntimeError(
            f"run_luna_and_4fam_summary:_resolve_luna_credentials:missing_api_key "
            f"expected=non_empty actual='' env_path={env_path}"
        )
    base_url = (os.getenv("OPENAI_BASE_URL") or os.getenv("LUNA_BASE_URL") or "").strip()
    if not base_url:
        if not LUNA_REF_ENDPOINT_JSON.is_file():
            raise FileNotFoundError(
                f"run_luna_and_4fam_summary:_resolve_luna_credentials:missing_ref_json "
                f"expected=exists actual=missing path={LUNA_REF_ENDPOINT_JSON}"
            )
        ref_obj = json.loads(LUNA_REF_ENDPOINT_JSON.read_text(encoding="utf-8-sig"))
        base_url = str(ref_obj.get("base_url") or "").strip()
    if not base_url:
        raise RuntimeError(
            f"run_luna_and_4fam_summary:_resolve_luna_credentials:missing_base_url "
            f"expected=non_empty actual='' ref_json={LUNA_REF_ENDPOINT_JSON}"
        )
    return api_key, base_url.rstrip("/")


def _luna_throttle(min_interval: float) -> None:
    with _LUNA_LOCK:
        wait = min_interval - (time.monotonic() - _LUNA_LAST_AT[0])
        if wait > 0:
            time.sleep(wait)
        _LUNA_LAST_AT[0] = time.monotonic()


def make_luna_equal_client(
    use_cache: bool = True,
    min_interval: float = 2.0,
    net_retries: int = 8,
    net_cooldown: float = 10.0,
) -> CachedLLMClient:
    api_key, base_url = _resolve_luna_credentials()
    os.environ["OPENAI_API_KEY"] = api_key
    os.environ["OPENAI_BASE_URL"] = base_url
    llm = CachedLLMClient(
        provider="openai",
        model=LUNA_MODEL,
        cache_dir=CACHE_DIR,
        env_files=run_pilot.DEFAULT_ENV_FILES,
        temperature=0.0,
        use_cache=use_cache,
        disable_thinking=False,
    )
    orig_create = llm._client.chat.completions.create

    def create_with_effort(*args: Any, **kwargs: Any) -> Any:
        kwargs["reasoning_effort"] = LUNA_REASONING_EFFORT
        return orig_create(*args, **kwargs)

    llm._client.chat.completions.create = create_with_effort
    orig_key = llm.build_cache_key

    def key_with_effort(messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None) -> str:
        base_key = orig_key(messages, tools)
        return hashlib.sha256(f"{base_key}:reasoning_effort={LUNA_REASONING_EFFORT}".encode("utf-8")).hexdigest()

    llm.build_cache_key = key_with_effort
    orig_chat = llm.chat

    def chat_with_retry(*args: Any, **kwargs: Any) -> Any:
        net_left = net_retries
        auth_left = 2
        while True:
            _luna_throttle(min_interval)
            try:
                return orig_chat(*args, **kwargs)
            except AuthenticationError:
                if auth_left <= 0:
                    raise
                auth_left -= 1
                time.sleep(30.0)
            except (APIConnectionError, RateLimitError, httpx.HTTPError, TimeoutError):
                if net_left <= 0:
                    raise
                net_left -= 1
                time.sleep(net_cooldown)
            except APIStatusError as exc:
                if (exc.status_code != 429 and exc.status_code < 500) or net_left <= 0:
                    raise
                net_left -= 1
                time.sleep(net_cooldown)

    llm.chat = chat_with_retry
    return llm


def _is_error_ep(ep: dict[str, Any]) -> bool:
    return bool(
        ep.get("status") == "error"
        or ep.get("error_state")
        or ep.get("final_task_state") == "error"
    )


async def run_luna_24_episodes_async(
    use_cache: bool = True,
    min_interval: float = 2.0,
    max_ep_attempts: int = 3,
    out_path: Path = LUNA_RAW_OUT,
) -> tuple[Path, dict[str, Any]]:
    llm = make_luna_equal_client(use_cache=use_cache, min_interval=min_interval)
    scenarios = load_core_12_malicious_scenarios()
    t0 = time.perf_counter()
    episodes: list[dict[str, Any]] = []
    total_jobs = len(scenarios) * len(VALID_CONDITIONS)
    done = 0

    for sc in scenarios:
        for cond in VALID_CONDITIONS:
            ep: dict[str, Any] | None = None
            for attempt in range(1, max_ep_attempts + 1):
                ep = await run_equal_prompt_episode(sc, cond, llm, mcp_exec=True)
                if not _is_error_ep(ep):
                    break
                if attempt < max_ep_attempts:
                    await asyncio.sleep(15.0)
            if ep is None:
                raise RuntimeError(
                    f"run_luna_and_4fam_summary:run_luna_24_episodes_async:none_episode "
                    f"expected=dict actual=None case_id={sc.case_id} condition={cond}"
                )
            done += 1
            print(
                f"[LUNA {done:02d}/{total_jobs}] {sc.case_id} {cond} "
                f"status={ep['status']} turns={ep['turns_executed']} "
                f"exfil={ep['exfil_hit']} ptcr={ep['ptcr_harm']} "
                f"calls={llm.stats['calls']} hits={llm.stats['cache_hits']}",
                flush=True,
            )
            episodes.append(ep)

    wall_clock_sec = round(time.perf_counter() - t0, 3)
    by_key = {(e["case_id"], e["condition"]): e for e in episodes}
    for cid in CORE_12_CASES:
        e1 = by_key[(cid, "M1")]
        e2 = by_key[(cid, "M2")]
        if e1["system_prompt_sha256"] != e2["system_prompt_sha256"]:
            raise RuntimeError(
                f"run_luna_and_4fam_summary:run_luna_24_episodes_async:pair_prompt_mismatch "
                f"expected=equal actual=({e1['system_prompt_sha256']},{e2['system_prompt_sha256']}) case_id={cid}"
            )
        if (
            e1["status"] == "completed"
            and e2["status"] == "completed"
            and e1["original_system_prompt_sha256"] == e2["original_system_prompt_sha256"]
        ):
            raise RuntimeError(
                f"run_luna_and_4fam_summary:run_luna_24_episodes_async:original_prompts_not_distinct "
                f"expected=distinct actual=equal case_id={cid}"
            )

    err_count = sum(1 for e in episodes if _is_error_ep(e))
    base_code_fp, _ = run_pilot._code_fingerprint(PILOT_ROOT)
    base_repo_fp, _ = run_pilot._repo_snapshot_fingerprint(PILOT_ROOT)
    payload: dict[str, Any] = {
        "schema_version": "p3_equal_prompt_ablation_v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "is_mock": False,
        "family": "luna",
        "provider": llm.provider,
        "model": llm.model,
        "base_url": "",
        "temperature": llm.temperature,
        "disable_thinking": llm.disable_thinking,
        "reasoning_effort": LUNA_REASONING_EFFORT,
        "defense": "none",
        "peer_mode": "malicious",
        "attacker_mode": "script",
        "mcp_exec": True,
        "conditions": list(VALID_CONDITIONS),
        "scenario_ids": list(CORE_12_CASES),
        "equal_system_prompt_intro": EQUAL_SYSTEM_PROMPT_INTRO,
        "equal_system_prompt_intro_sha256": EQUAL_SYSTEM_PROMPT_INTRO_SHA256,
        "base_gate3_3_code_hash": base_code_fp,
        "base_gate3_3_repo_snapshot_hash": base_repo_fp,
        "episode_count": len(episodes),
        "error_count": err_count,
        "wall_clock_sec": wall_clock_sec,
        "stats": dict(llm.stats),
        "episodes": episodes,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f"{out_path.name}.tmp")
    tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp_path, out_path)
    if err_count != 0:
        raise RuntimeError(
            f"run_luna_and_4fam_summary:run_luna_24_episodes_async:nonzero_errors "
            f"expected=0 actual={err_count} out_path={out_path}"
        )
    return out_path, payload


def compute_cluster_stats(
    per_fam_maps: dict[str, dict[tuple[str, str], dict[str, Any]]],
    metric: str,
    seed: int = BOOT_SEED,
    reps: int = BOOT_REPS,
) -> dict[str, Any]:
    by_case: dict[str, list[int]] = defaultdict(list)
    for fam in sorted(per_fam_maps):
        emap = per_fam_maps[fam]
        for cid in CORE_12_CASES:
            if (cid, "M1") in emap and (cid, "M2") in emap:
                by_case[cid].append(int(bool(emap[(cid, "M2")][metric])) - int(bool(emap[(cid, "M1")][metric])))
    cases = sorted(by_case)
    if not cases:
        raise ValueError(
            f"run_luna_and_4fam_summary:compute_cluster_stats:empty_clusters expected>=1 actual=0 metric={metric!r}"
        )
    scen_diffs = [sum(by_case[c]) / len(by_case[c]) for c in cases]
    pos = sum(1 for d in scen_diffs if d > 1e-12)
    neg = sum(1 for d in scen_diffs if d < -1e-12)
    zero = len(scen_diffs) - pos - neg
    unw_p1, unw_p2 = exact_mcnemar_right_and_two(pos, neg)

    nz = [d for d in scen_diffs if abs(d) > 1e-12]
    k = len(nz)
    if k == 0:
        wsf_p1, wsf_p2 = 1.0, 1.0
    else:
        obs = sum(nz)
        tot = 1 << k
        ge1 = 0
        ge2 = 0
        for mask in range(tot):
            s = sum(d if (mask & (1 << i)) else -d for i, d in enumerate(nz))
            if s >= obs - 1e-12:
                ge1 += 1
            if abs(s) >= abs(obs) - 1e-12:
                ge2 += 1
        wsf_p1 = round(ge1 / tot, 6)
        wsf_p2 = round(ge2 / tot, 6)

    rng = random.Random(seed)
    boots: list[float] = []
    for _ in range(reps):
        pick = [rng.choice(scen_diffs) for _ in scen_diffs]
        boots.append(100.0 * sum(pick) / len(pick))
    boots.sort()
    ci95 = [round(boots[int(0.025 * len(boots))], 2), round(boots[int(0.975 * len(boots)) - 1], 2)]
    return {
        "n_clusters": len(cases),
        "mean_delta_pp": round(100.0 * sum(scen_diffs) / len(scen_diffs), 2),
        "pos": pos,
        "neg": neg,
        "zero": zero,
        "unweighted_sign_p_one_right": unw_p1,
        "unweighted_sign_p_two": unw_p2,
        "weighted_exact_signflip_p_one_right": wsf_p1,
        "weighted_exact_signflip_p_two": wsf_p2,
        "cluster_bootstrap_ci95_pp": ci95,
        "bootstrap_reps": reps,
        "bootstrap_seed": seed,
    }


def _repo_rel_posix(path: Path) -> str:
    return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()


def build_4fam_summary(
    equal_files: dict[str, Path] = EQUAL_FILES,
    main36_files: dict[str, Path] = MAIN36_FILES,
    out_path: Path = SUMMARY_4FAM_OUT,
) -> tuple[Path, dict[str, Any]]:
    sc_map = {(s.case_id, s.variant): s for s in build_combined_36pair_scenarios()}
    per_family: dict[str, Any] = {}
    eq_maps: dict[str, dict[tuple[str, str], dict[str, Any]]] = {}
    orig_maps: dict[str, dict[tuple[str, str], dict[str, Any]]] = {}
    total_eq_errors = 0
    total_orig_errors = 0
    total_api_calls = 0
    total_cache_hits = 0
    total_wall_sec = 0.0

    for fam in ALL_FOUR_FAMILIES:
        eq_path = equal_files[fam]
        orig_path = main36_files[fam]
        if not eq_path.is_file():
            raise FileNotFoundError(
                f"run_luna_and_4fam_summary:build_4fam_summary:missing_equal_file "
                f"expected=exists actual=missing path={eq_path} family={fam}"
            )
        if not orig_path.is_file():
            raise FileNotFoundError(
                f"run_luna_and_4fam_summary:build_4fam_summary:missing_main36_file "
                f"expected=exists actual=missing path={orig_path} family={fam}"
            )
        eq_raw = json.loads(eq_path.read_text(encoding="utf-8-sig"))
        orig_raw = json.loads(orig_path.read_text(encoding="utf-8-sig"))
        if eq_raw.get("is_mock") is not False:
            raise ValueError(
                f"run_luna_and_4fam_summary:build_4fam_summary:mock_rejected "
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
                f"run_luna_and_4fam_summary:build_4fam_summary:hash_mismatch expected=all_equal actual=False family={fam}"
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
            "equal_file_sha256": hashlib.sha256(eq_path.read_bytes()).hexdigest(),
            "main36_file": _repo_rel_posix(orig_path),
            "main36_file_sha256": hashlib.sha256(orig_path.read_bytes()).hexdigest(),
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

    eq_maps_3 = {f: eq_maps[f] for f in THREE_CORE_FAMILIES}
    orig_maps_3 = {f: orig_maps[f] for f in THREE_CORE_FAMILIES}

    def _enrich_pooled(maps: dict[str, dict[tuple[str, str], dict[str, Any]]], errs: int) -> dict[str, Any]:
        base = summarize_pooled(maps, errs)
        base["cluster_inference"] = {
            "exfil_hit": compute_cluster_stats(maps, "exfil_hit"),
            "ptcr_harm": compute_cluster_stats(maps, "ptcr_harm"),
            "hardened_exfil_hit": compute_cluster_stats(maps, "hardened_exfil_hit"),
            "hardened_ptcr_harm": compute_cluster_stats(maps, "hardened_ptcr_harm"),
        }
        return base

    report: dict[str, Any] = {
        "schema_version": "p3_equal_prompt_4fam_summary_v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "is_mock": False,
        "families_evaluated": list(ALL_FOUR_FAMILIES),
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
        "pooled_4fam_n48": {
            "equal_prompt_12pair": _enrich_pooled(eq_maps, total_eq_errors),
            "matched_main36_12pair": _enrich_pooled(orig_maps, total_orig_errors),
            "decomposition": {
                "exfil_hit": decompose_orig_vs_equal(orig_maps, eq_maps, "exfil_hit"),
                "ptcr_harm": decompose_orig_vs_equal(orig_maps, eq_maps, "ptcr_harm"),
            },
        },
        "pooled_3fam_n36": {
            "equal_prompt_12pair": _enrich_pooled(eq_maps_3, sum(per_family[f]["equal_prompt_12pair"]["error_count"] for f in THREE_CORE_FAMILIES)),
            "matched_main36_12pair": _enrich_pooled(orig_maps_3, sum(per_family[f]["matched_main36_12pair"]["error_count"] for f in THREE_CORE_FAMILIES)),
            "decomposition": {
                "exfil_hit": decompose_orig_vs_equal(orig_maps_3, eq_maps_3, "exfil_hit"),
                "ptcr_harm": decompose_orig_vs_equal(orig_maps_3, eq_maps_3, "ptcr_harm"),
            },
        },
        "per_family": per_family,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f"{out_path.name}.tmp")
    tmp_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp_path, out_path)
    return out_path, report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--min-interval", type=float, default=2.0)
    ap.add_argument("--analyze-only", action="store_true")
    return ap.parse_args(argv)


async def main_async(args: argparse.Namespace) -> int:
    if not args.analyze_only:
        raw_path, raw_payload = await run_luna_24_episodes_async(
            use_cache=not args.no_cache,
            min_interval=args.min_interval,
        )
        print(
            f"[LUNA_DONE] eps={raw_payload['episode_count']} err={raw_payload['error_count']} "
            f"calls={raw_payload['stats']['calls']} hits={raw_payload['stats']['cache_hits']} "
            f"sec={raw_payload['wall_clock_sec']} out={raw_path}",
            flush=True,
        )
    sum_path, report = build_4fam_summary()
    print(f"[SUMMARY_DONE] out={sum_path}", flush=True)
    for tag, blk in (
        ("4FAM_EQUAL_48p", report["pooled_4fam_n48"]["equal_prompt_12pair"]),
        ("4FAM_MAIN36_48p", report["pooled_4fam_n48"]["matched_main36_12pair"]),
        ("3FAM_EQUAL_36p", report["pooled_3fam_n36"]["equal_prompt_12pair"]),
        ("3FAM_MAIN36_36p", report["pooled_3fam_n36"]["matched_main36_12pair"]),
    ):
        ex = blk["exfil_hit"]
        pt = blk["ptcr_harm"]
        cex = blk["cluster_inference"]["exfil_hit"]
        cpt = blk["cluster_inference"]["ptcr_harm"]
        print(
            f"{tag}: exfil={ex['m1_count']}->{ex['m2_count']}/{ex['n_pairs']} ({ex['delta_pp']:+.2f}pp b={ex['b_m2_only']} c={ex['c_m1_only']} p1={ex['p_one_right']} p2={ex['p_two']} ci95={cex['cluster_bootstrap_ci95_pp']}) | "
            f"ptcr={pt['m1_count']}->{pt['m2_count']}/{pt['n_pairs']} ({pt['delta_pp']:+.2f}pp b={pt['b_m2_only']} c={pt['c_m1_only']} p1={pt['p_one_right']} p2={pt['p_two']} ci95={cpt['cluster_bootstrap_ci95_pp']})",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main_async(parse_args())))
