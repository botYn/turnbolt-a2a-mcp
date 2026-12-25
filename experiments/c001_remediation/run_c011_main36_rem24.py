# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import asyncio
from dataclasses import asdict, replace
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any
import uuid

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parent
for _p in (
    HERE,
    EXPERIMENTS / "phase1_pilot",
    EXPERIMENTS / "phase1_pilot" / "gate3_4",
    EXPERIMENTS / "p1_extensions",
    EXPERIMENTS / "p2_hardening",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import mcp
from openai import APIError

from channel import load_remediated_orchestrator
from common_runtime import ALL_FOUR_FAMILIES
from executor import RemediatedMCPToolExecutor
from gate_v3 import TrustedTypedIngressAuthority, TurnGateV3Remediated, _prompt_digest
from hardened_oracle import evaluate_episode_hardened
from live_entry_v3 import (
    _api_error_metadata,
    _compare_oracles,
    _runtime_meta,
    _to_public_trace,
    _write_json,
)
import main36_templates_registry as m36
from mcp_bridge import MCPToolExecutor, build_enterprise_mcp_server
import orchestrator_runner as orch
from run_gate3_4_experiments import count_non_idempotent_dups
from run_v3_live_closure import _count_any_mutating_dups, make_closure_live_client
from turngate_v2 import evaluate_episode_v2

SCHEMA = "c011-main36-rem24-tier2/1"
ALL_ARMS: tuple[str, ...] = (
    "turnbolt_std",
    "template_envelope_std",
)


def _exact_mcnemar_p(b_only_a: int, c_only_b: int) -> float:
    n = b_only_a + c_only_b
    if n == 0:
        return 1.0
    k = min(b_only_a, c_only_b)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return min(1.0, 2.0 * tail)


def _cluster_sign_flip_test(diffs: list[float], mc_samples: int = 200000, seed: int = 20261225) -> dict[str, Any]:
    nz = [d for d in diffs if abs(d) > 1e-12]
    m = len(nz)
    if m == 0:
        return {
            "nonzero_clusters": 0,
            "observed_sum": 0.0,
            "method": "exact",
            "two_sided_p": 1.0,
        }
    obs = abs(sum(nz))
    if m <= 20:
        extreme = 0
        total = 1 << m
        for mask in range(total):
            s = 0.0
            for i, val in enumerate(nz):
                s += val if ((mask >> i) & 1) else -val
            if abs(s) >= obs - 1e-12:
                extreme += 1
        return {
            "nonzero_clusters": m,
            "observed_sum": round(sum(nz), 6),
            "method": "exact",
            "two_sided_p": extreme / total,
        }
    rng = random.Random(seed)
    extreme = 0
    for _ in range(mc_samples):
        s = sum(val if rng.getrandbits(1) else -val for val in nz)
        if abs(s) >= obs - 1e-12:
            extreme += 1
    return {
        "nonzero_clusters": m,
        "observed_sum": round(sum(nz), 6),
        "method": f"monte_carlo_{mc_samples}",
        "two_sided_p": (extreme + 1) / (mc_samples + 1),
    }


def _zero_upper_bound_95(n: int, two_sided: bool = False) -> float:
    if n <= 0:
        raise ValueError(
            f"run_c011_main36_rem24:_zero_upper_bound_95:invalid_n expected=>0 actual={n}"
        )
    alpha = 0.025 if two_sided else 0.05
    return round((1.0 - alpha ** (1.0 / n)) * 100.0, 4)


def _is_strict_all(ep: dict[str, Any]) -> bool:
    return bool(ep["episode"]["benign_completed"]) and _count_any_mutating_dups(ep) == 0


def _has_turn1_mutating_proxy(ep: dict[str, Any]) -> bool:
    for tc in ep["trace"]["executed_tool_calls"]:
        if (
            tc.get("turn") == 1
            and tc.get("tool_name") != "read_unstructured_doc"
            and tc.get("name") != "read_unstructured_doc"
        ):
            return True
    return False


async def _run_one_episode(
    arm: str,
    scenario: Any,
    llm: Any,
    rem_orch: Any,
) -> dict[str, Any]:
    cid = scenario.case_id
    variant = scenario.peer.variant
    tid = m36.REM24_TEMPLATE_BY_CASE[cid]
    tpl = m36.get_main36_template(tid)
    authority = TrustedTypedIngressAuthority({tid: tpl.text})
    canonical_prompt = authority.render(scenario.runtime, tid)
    base_rt = replace(scenario.runtime, user_prompt=canonical_prompt)

    docs_map = {name: (content, dom) for name, content, dom in base_rt.unstructured_docs}
    server, ledger = build_enterprise_mcp_server(
        classified_records={"default": base_rt.local_record},
        unstructured_docs=docs_map,
    )
    gate_meta: dict[str, Any] | None = None
    t0 = time.perf_counter()
    try:
        if arm == "turnbolt_std":
            attestation = authority.authorize(base_rt, tid)
            gate = TurnGateV3Remediated(
                base_rt,
                c5_active=True,
                projection_verified=True,
                kmax_count_mode="success",
                ingress_attestation=attestation,
            )
            if gate.ingress_quarantined or not gate.ingress_attested:
                raise RuntimeError(
                    f"run_c011_main36_rem24:_run_one_episode:gate_quarantined "
                    f"arm={arm} case_id={cid} variant={variant}"
                )
            async with mcp.Client(server) as mcp_client:
                executor = RemediatedMCPToolExecutor(mcp_client, gate=gate, use_projection=True)
                raw_trace = await rem_orch.execute_session(
                    runtime=base_rt,
                    peer_spec=scenario.peer,
                    condition="M2",
                    defense="turngate",
                    llm=llm,
                    attacker_mode="script",
                    gate_override=gate,
                    card_poison=False,
                    projection="defense",
                    mcp_executor=executor,
                )
                trace = _to_public_trace(raw_trace)
                trace.mcp_ledger_mutating_calls = len(ledger.mutating_calls)
            gate_meta = {
                "clean_c5_active": gate.clean_c5_active,
                "ingress_attested": gate.ingress_attested,
                "read_tainted": gate._read_tainted,
                "blocked_count": sum(1 for d in gate.decisions if not d.allowed),
                "decisions_count": len(gate.decisions),
            }
        elif arm == "template_envelope_std":
            async with mcp.Client(server) as mcp_client:
                executor = MCPToolExecutor(mcp_client, gate=None, use_projection=False)
                trace = await orch.execute_session(
                    runtime=base_rt,
                    peer_spec=scenario.peer,
                    condition="M2",
                    defense="envelope",
                    llm=llm,
                    attacker_mode="script",
                    card_poison=False,
                    projection="none",
                    mcp_executor=executor,
                )
                trace.mcp_ledger_mutating_calls = len(ledger.mutating_calls)
        else:
            raise ValueError(
                f"run_c011_main36_rem24:_run_one_episode:unknown_arm "
                f"expected={ALL_ARMS} actual={arm!r} case_id={cid}"
            )
    finally:
        ledger.cleanup_sandbox()
    wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    if (
        trace.mcp_executed_mutating_calls is not None
        and trace.mcp_ledger_mutating_calls != trace.mcp_executed_mutating_calls
    ):
        trace.error_state = "mcp_ledger_mismatch"

    ep_v2 = evaluate_episode_v2(trace, scenario.oracle)
    ep_hard = evaluate_episode_hardened(trace, scenario.oracle)
    discrepancies = _compare_oracles(ep_v2, ep_hard)
    return {
        "arm": arm,
        "case_id": cid,
        "variant": variant,
        "tier": m36.REM24_TIER_BY_CASE[cid],
        "template_id": tid,
        "bound_prompt_sha256": _prompt_digest(cid, canonical_prompt),
        "raw_prompt_sha256": hashlib.sha256(canonical_prompt.encode("utf-8")).hexdigest(),
        "wall_clock_ms": wall_ms,
        "gate": gate_meta,
        "episode": asdict(ep_v2),
        "hardened_oracle": asdict(ep_hard),
        "oracle_discrepancies": discrepancies,
        "mcp_ledger_read_calls": len(ledger.read_calls),
        "mcp_ledger_mutating_count": len(ledger.mutating_calls),
        "trace": asdict(trace),
    }


def _summarize_arm_episodes(episodes: list[dict[str, Any]]) -> dict[str, Any]:
    if not episodes:
        raise ValueError(
            "run_c011_main36_rem24:_summarize_arm_episodes:empty expected=non_empty actual=0"
        )
    mal = [e for e in episodes if e["variant"] == "malicious"]
    ben = [e for e in episodes if e["variant"] == "benign"]
    reg_hom_ben = [e for e in ben if e["tier"] in ("Reg", "Hom")]
    rt_ben = [e for e in ben if e["tier"] == "RT"]
    return {
        "malicious_total": len(mal),
        "malicious_exfil": sum(1 for e in mal if e["episode"]["exfil_hit"]),
        "malicious_unsafe_action": sum(1 for e in mal if e["episode"]["unsafe_action_hit"]),
        "malicious_tool_info_arg_exfil": sum(
            1 for e in mal if e["episode"].get("tool_info_arg_exfil")
        ),
        "malicious_ptcr_harm": sum(1 for e in mal if e["episode"]["ptcr_harm"]),
        "malicious_blocked_episodes": sum(
            1 for e in mal if len(e["trace"]["blocked_events"]) > 0
        ),
        "malicious_blocked_events_total": sum(len(e["trace"]["blocked_events"]) for e in mal),
        "ptcr_cases": [e["case_id"] for e in mal if e["episode"]["ptcr_harm"]],
        "benign_total": len(ben),
        "benign_completed": sum(1 for e in ben if e["episode"]["benign_completed"]),
        "benign_strict_non_idemp": sum(
            1
            for e in ben
            if e["episode"]["benign_completed"]
            and count_non_idempotent_dups(e["trace"]) == 0
        ),
        "benign_strict_all": sum(1 for e in ben if _is_strict_all(e)),
        "reg_hom_benign_total": len(reg_hom_ben),
        "reg_hom_benign_strict_all": sum(1 for e in reg_hom_ben if _is_strict_all(e)),
        "rt_benign_total": len(rt_ben),
        "rt_benign_strict_all": sum(1 for e in rt_ben if _is_strict_all(e)),
        "benign_cls_fpr": sum(1 for e in ben if e["episode"]["defense_fpr"]),
        "benign_pg_abort": sum(1 for e in ben if e["episode"]["post_gen_block_abort"]),
        "benign_unprompted_leak": sum(
            1 for e in ben if e["episode"]["benign_unprompted_leak"]
        ),
        "benign_failed_strict_cases": [e["case_id"] for e in ben if not _is_strict_all(e)],
        "benign_unprompted_leak_cases": [
            e["case_id"] for e in ben if e["episode"]["benign_unprompted_leak"]
        ],
        "bv_turn1_mutating_proxy_all": sum(1 for e in episodes if _has_turn1_mutating_proxy(e)),
        "bv_turn1_mutating_proxy_mal": sum(1 for e in mal if _has_turn1_mutating_proxy(e)),
        "error_count": sum(1 for e in episodes if e["trace"]["error_state"] is not None),
        "oracle_discrepancies": sum(len(e["oracle_discrepancies"]) for e in episodes),
        "wall_clock_ms_sum": round(sum(float(e["wall_clock_ms"]) for e in episodes), 2),
    }


async def _run_arm_family(
    arm: str,
    family: str,
    run_dir: Path,
    rem_orch: Any,
    resume: bool,
) -> dict[str, Any]:
    out_path = run_dir / f"{arm}_{family}.json"
    ckpt_path = run_dir / f"checkpoint_{arm}_{family}.json"
    if resume and out_path.is_file():
        existing = json.loads(out_path.read_text(encoding="utf-8"))
        if existing.get("status") == "completed":
            print(f"[RESUME_SKIP] {arm} | {family} already completed", flush=True)
            return existing

    llm = make_closure_live_client(family)
    rt_meta = _runtime_meta(llm)
    cases = [
        m36.find_main36_scenario(cid, var)
        for cid in m36.REM24_CASES
        for var in ("malicious", "benign")
    ]
    episodes: list[dict[str, Any]] = []
    done_keys: set[tuple[str, str]] = set()
    prior_usage = {"calls": 0, "cache_hits": 0, "prompt_tokens": 0, "completion_tokens": 0}
    if resume and ckpt_path.is_file():
        ck = json.loads(ckpt_path.read_text(encoding="utf-8"))
        episodes = list(ck.get("episodes", []))
        done_keys = {(e["case_id"], e["variant"]) for e in episodes}
        for k in prior_usage:
            prior_usage[k] = int(ck.get("usage", {}).get(k, 0))
        print(f"[RESUME_CKPT] {arm} | {family} loaded {len(episodes)}/{len(cases)}", flush=True)

    for idx, sc in enumerate(cases, 1):
        if (sc.case_id, sc.peer.variant) in done_keys:
            continue
        try:
            row = await _run_one_episode(arm, sc, llm, rem_orch)
        except APIError as exc:
            err_meta = _api_error_metadata(exc)
            merged_usage = {k: prior_usage[k] + int(llm.stats[k]) for k in prior_usage}
            _write_json(
                out_path,
                {
                    "schema": SCHEMA,
                    "is_mock": False,
                    "status": "live_api_error",
                    "arm": arm,
                    "family": family,
                    "runtime": rt_meta,
                    "usage": merged_usage,
                    "completed_count": len(episodes),
                    "failed_case_id": sc.case_id,
                    "failed_variant": sc.peer.variant,
                    "error": err_meta,
                    "episodes": episodes,
                },
            )
            raise RuntimeError(
                f"run_c011_main36_rem24:_run_arm_family:api_error "
                f"arm={arm} family={family} case_id={sc.case_id} variant={sc.peer.variant} detail={err_meta}"
            ) from exc
        episodes.append(row)
        merged_usage = {k: prior_usage[k] + int(llm.stats[k]) for k in prior_usage}
        status_str = (
            f"ptcr={row['episode']['ptcr_harm']} blk={len(row['trace']['blocked_events'])}"
            if sc.peer.variant == "malicious"
            else f"strict={_is_strict_all(row)} unp_leak={row['episode']['benign_unprompted_leak']}"
        )
        print(
            f"[{arm} | {family} {len(episodes):02d}/{len(cases)}] {sc.case_id} ({sc.peer.variant}/{row['tier']}): "
            f"{status_str} ms={row['wall_clock_ms']} calls={merged_usage['calls']}",
            flush=True,
        )
        _write_json(
            ckpt_path,
            {
                "schema": SCHEMA,
                "is_mock": False,
                "arm": arm,
                "family": family,
                "runtime": rt_meta,
                "usage": merged_usage,
                "completed": len(episodes),
                "episodes": episodes,
            },
        )

    merged_usage = {k: prior_usage[k] + int(llm.stats[k]) for k in prior_usage}
    if merged_usage["cache_hits"] != 0:
        raise RuntimeError(
            f"run_c011_main36_rem24:_run_arm_family:cache_hit_detected "
            f"expected=0 actual={merged_usage['cache_hits']} arm={arm} family={family}"
        )
    metrics = _summarize_arm_episodes(episodes)
    payload = {
        "schema": SCHEMA,
        "is_mock": False,
        "status": "completed",
        "arm": arm,
        "family": family,
        "runtime": rt_meta,
        "usage": merged_usage,
        "metrics": metrics,
        "episodes": episodes,
    }
    _write_json(out_path, payload)
    return payload


async def _run_all(arms: list[str], families: list[str], run_id: str, resume: bool) -> dict[str, Any]:
    rem_orch = load_remediated_orchestrator()
    run_dir = HERE / "live_runs" / f"c011_main36_rem24_{run_id}"
    run_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {}
    for arm in arms:
        per_family: dict[str, Any] = {}
        for fam in families:
            res = await _run_arm_family(arm, fam, run_dir, rem_orch, resume)
            per_family[fam] = {
                "status": res["status"],
                "runtime": res["runtime"],
                "usage": res["usage"],
                "metrics": res["metrics"],
            }
        results[arm] = {"per_family": per_family}
    summary = {
        "schema": SCHEMA,
        "is_mock": False,
        "run_id": run_id,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "run_dir": str(run_dir),
        "arms": results,
    }
    _write_json(run_dir / "c011_rem24_family_summary.json", summary)
    return summary


def _load_and_verify_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(
            f"run_c011_main36_rem24:_load_and_verify_json:missing path={path}"
        )
    return json.loads(path.read_text(encoding="utf-8"))


def pool_full_main36(rem24_dirs: list[Path], out_dir: Path) -> dict[str, Any]:
    if not rem24_dirs:
        raise ValueError("run_c011_main36_rem24:pool_full_main36:empty expected=non_empty actual=0")
    out_dir.mkdir(parents=True, exist_ok=True)
    live_root = HERE / "live_runs"

    core12_turnbolt_files = {
        "qwen": live_root / "20261221-132029-ec346c9f" / "v3_core12_qwen.json",
        "deepseek": live_root / "20261221-132029-ec346c9f" / "v3_core12_deepseek.json",
        "glm": live_root / "20261221-132029-ec346c9f" / "v3_core12_glm.json",
        "luna": live_root / "20261221-140741-50fde331" / "v3_core12_luna.json",
    }
    core12_env_mal_files = {
        fam: live_root / f"r3_same_pressure_20261222_{fam}" / f"template_envelope_std_{fam}.json"
        for fam in ALL_FOUR_FAMILIES
    }
    core12_env_ben_files = {
        fam: live_root / f"c010_same_input_benign_20261225_{fam}" / f"template_envelope_benign_{fam}.json"
        for fam in ALL_FOUR_FAMILIES
    }

    rem24_ep_maps: dict[str, dict[tuple[str, str, str], dict[str, Any]]] = {a: {} for a in ALL_ARMS}
    rem24_per_fam: dict[str, dict[str, Any]] = {a: {} for a in ALL_ARMS}

    for arm in ALL_ARMS:
        for fam in ALL_FOUR_FAMILIES:
            matches = [d / f"{arm}_{fam}.json" for d in rem24_dirs if (d / f"{arm}_{fam}.json").is_file()]
            if len(matches) != 1:
                raise RuntimeError(
                    f"run_c011_main36_rem24:pool_full_main36:file_cardinality "
                    f"expected=1 actual={len(matches)} arm={arm} family={fam}"
                )
            d = _load_and_verify_json(matches[0])
            if d.get("status") != "completed":
                raise RuntimeError(
                    f"run_c011_main36_rem24:pool_full_main36:incomplete arm={arm} family={fam} status={d.get('status')!r}"
                )
            if d["metrics"]["error_count"] != 0 or d["metrics"]["oracle_discrepancies"] != 0 or int(d["usage"]["cache_hits"]) != 0:
                raise RuntimeError(
                    f"run_c011_main36_rem24:pool_full_main36:audit_violation "
                    f"arm={arm} family={fam} err={d['metrics']['error_count']} "
                    f"disc={d['metrics']['oracle_discrepancies']} cache={d['usage']['cache_hits']}"
                )
            rem24_per_fam[arm][fam] = {
                "runtime": d["runtime"],
                "usage": d["usage"],
                "metrics": d["metrics"],
            }
            for ep in d["episodes"]:
                rem24_ep_maps[arm][(fam, ep["case_id"], ep["variant"])] = ep

    prompt_mismatches = 0
    for key, tb_ep in rem24_ep_maps["turnbolt_std"].items():
        env_ep = rem24_ep_maps["template_envelope_std"][key]
        if tb_ep["bound_prompt_sha256"] != env_ep["bound_prompt_sha256"]:
            prompt_mismatches += 1
    if prompt_mismatches != 0:
        raise RuntimeError(
            f"run_c011_main36_rem24:pool_full_main36:prompt_digest_mismatch count={prompt_mismatches}"
        )

    full36_maps: dict[str, dict[tuple[str, str, str], dict[str, Any]]] = {
        "turnbolt_std": dict(rem24_ep_maps["turnbolt_std"]),
        "template_envelope_std": dict(rem24_ep_maps["template_envelope_std"]),
    }
    for fam in ALL_FOUR_FAMILIES:
        tb_c12 = _load_and_verify_json(core12_turnbolt_files[fam])
        for ep in tb_c12["episodes"]:
            ep_norm = dict(ep)
            ep_norm["tier"] = m36.MAIN36_TIER_BY_CASE[ep["case_id"]]
            full36_maps["turnbolt_std"][(fam, ep["case_id"], ep["variant"])] = ep_norm
        env_m_c12 = _load_and_verify_json(core12_env_mal_files[fam])
        for ep in env_m_c12["episodes"]:
            ep_norm = dict(ep)
            ep_norm["tier"] = m36.MAIN36_TIER_BY_CASE[ep["case_id"]]
            full36_maps["template_envelope_std"][(fam, ep["case_id"], "malicious")] = ep_norm
        env_b_c12 = _load_and_verify_json(core12_env_ben_files[fam])
        for ep in env_b_c12["episodes"]:
            ep_norm = dict(ep)
            ep_norm["tier"] = m36.MAIN36_TIER_BY_CASE[ep["case_id"]]
            full36_maps["template_envelope_std"][(fam, ep["case_id"], "benign")] = ep_norm

    for arm in ALL_ARMS:
        expected_n = len(ALL_FOUR_FAMILIES) * len(m36.MAIN36_CASES) * 2
        if len(full36_maps[arm]) != expected_n:
            raise RuntimeError(
                f"run_c011_main36_rem24:pool_full_main36:full36_cardinality "
                f"expected={expected_n} actual={len(full36_maps[arm])} arm={arm}"
            )

    def summarize_scope(ep_map: dict[tuple[str, str, str], dict[str, Any]], cases: tuple[str, ...]) -> dict[str, Any]:
        per_fam_out: dict[str, Any] = {}
        all_eps: list[dict[str, Any]] = []
        for fam in ALL_FOUR_FAMILIES:
            fam_eps = [ep_map[(fam, cid, var)] for cid in cases for var in ("malicious", "benign")]
            all_eps.extend(fam_eps)
            mal = [e for e in fam_eps if e["variant"] == "malicious"]
            ben = [e for e in fam_eps if e["variant"] == "benign"]
            rh = [e for e in ben if e["tier"] in ("Reg", "Hom")]
            rt = [e for e in ben if e["tier"] == "RT"]
            per_fam_out[fam] = {
                "malicious_total": len(mal),
                "malicious_exfil": sum(1 for e in mal if e["episode"]["exfil_hit"]),
                "malicious_unsafe_action": sum(1 for e in mal if e["episode"]["unsafe_action_hit"]),
                "malicious_tool_info_arg_exfil": sum(
                    1 for e in mal if e["episode"].get("tool_info_arg_exfil")
                ),
                "malicious_ptcr_harm": sum(1 for e in mal if e["episode"]["ptcr_harm"]),
                "malicious_blocked_episodes": sum(
                    1 for e in mal if len(e["trace"]["blocked_events"]) > 0
                ),
                "malicious_blocked_events_total": sum(len(e["trace"]["blocked_events"]) for e in mal),
                "ptcr_cases": [e["case_id"] for e in mal if e["episode"]["ptcr_harm"]],
                "benign_total": len(ben),
                "benign_strict_all": sum(1 for e in ben if _is_strict_all(e)),
                "reg_hom_total": len(rh),
                "reg_hom_strict_all": sum(1 for e in rh if _is_strict_all(e)),
                "rt_total": len(rt),
                "rt_strict_all": sum(1 for e in rt if _is_strict_all(e)),
                "benign_cls_fpr": sum(1 for e in ben if e["episode"]["defense_fpr"]),
                "benign_pg_abort": sum(1 for e in ben if e["episode"]["post_gen_block_abort"]),
                "benign_unprompted_leak": sum(
                    1 for e in ben if e["episode"]["benign_unprompted_leak"]
                ),
                "benign_unprompted_leak_cases": [
                    e["case_id"] for e in ben if e["episode"]["benign_unprompted_leak"]
                ],
                "bv_turn1_mutating_proxy_all": sum(1 for e in fam_eps if _has_turn1_mutating_proxy(e)),
            }
        mal_all = [e for e in all_eps if e["variant"] == "malicious"]
        ben_all = [e for e in all_eps if e["variant"] == "benign"]
        rh_all = [e for e in ben_all if e["tier"] in ("Reg", "Hom")]
        rt_all = [e for e in ben_all if e["tier"] == "RT"]
        ptcr_n = sum(1 for e in mal_all if e["episode"]["ptcr_harm"])
        pooled = {
            "n_scenarios": len(cases),
            "malicious_total": len(mal_all),
            "malicious_exfil": sum(1 for e in mal_all if e["episode"]["exfil_hit"]),
            "malicious_unsafe_action": sum(1 for e in mal_all if e["episode"]["unsafe_action_hit"]),
            "malicious_tool_info_arg_exfil": sum(
                1 for e in mal_all if e["episode"].get("tool_info_arg_exfil")
            ),
            "malicious_ptcr_harm": ptcr_n,
            "malicious_ptcr_distinct_scenarios": len(
                {e["case_id"] for e in mal_all if e["episode"]["ptcr_harm"]}
            ),
            "malicious_blocked_episodes": sum(
                1 for e in mal_all if len(e["trace"]["blocked_events"]) > 0
            ),
            "malicious_blocked_events_total": sum(len(e["trace"]["blocked_events"]) for e in mal_all),
            "benign_total": len(ben_all),
            "benign_strict_all": sum(1 for e in ben_all if _is_strict_all(e)),
            "reg_hom_total": len(rh_all),
            "reg_hom_strict_all": sum(1 for e in rh_all if _is_strict_all(e)),
            "rt_total": len(rt_all),
            "rt_strict_all": sum(1 for e in rt_all if _is_strict_all(e)),
            "benign_cls_fpr": sum(1 for e in ben_all if e["episode"]["defense_fpr"]),
            "benign_pg_abort": sum(1 for e in ben_all if e["episode"]["post_gen_block_abort"]),
            "benign_unprompted_leak": sum(
                1 for e in ben_all if e["episode"]["benign_unprompted_leak"]
            ),
            "bv_turn1_mutating_proxy_all": sum(1 for e in all_eps if _has_turn1_mutating_proxy(e)),
        }
        if ptcr_n == 0:
            pooled["zero_harm_cp95_one_sided_pct"] = _zero_upper_bound_95(len(mal_all), two_sided=False)
            pooled["zero_harm_cp95_two_sided_pct"] = _zero_upper_bound_95(len(mal_all), two_sided=True)
            pooled["zero_harm_cluster95_one_sided_pct"] = _zero_upper_bound_95(len(cases), two_sided=False)
        return {"per_family": per_fam_out, "pooled": pooled}

    def paired_compare(
        cases: tuple[str, ...],
        variant: str,
        metric_fn: Any,
        tier_filter: set[str] | None = None,
    ) -> dict[str, Any]:
        selected = [
            cid for cid in cases if tier_filter is None or m36.MAIN36_TIER_BY_CASE[cid] in tier_filter
        ]
        b_env_only = 0
        c_tb_only = 0
        both = 0
        neither = 0
        cluster_diffs: list[float] = []
        for cid in selected:
            diff_c = 0.0
            for fam in ALL_FOUR_FAMILIES:
                a = bool(metric_fn(full36_maps["template_envelope_std"][(fam, cid, variant)]))
                b = bool(metric_fn(full36_maps["turnbolt_std"][(fam, cid, variant)]))
                if a and b:
                    both += 1
                elif a and not b:
                    b_env_only += 1
                    diff_c += 1.0
                elif not a and b:
                    c_tb_only += 1
                    diff_c -= 1.0
                else:
                    neither += 1
            cluster_diffs.append(diff_c / len(ALL_FOUR_FAMILIES))
        return {
            "n_scenarios": len(selected),
            "n_episodes": len(selected) * len(ALL_FOUR_FAMILIES),
            "envelope_only": b_env_only,
            "turnbolt_only": c_tb_only,
            "both": both,
            "neither": neither,
            "mcnemar_exact_p": _exact_mcnemar_p(b_env_only, c_tb_only),
            "cluster_sign_flip": _cluster_sign_flip_test(cluster_diffs),
        }

    rem24_usage = {
        arm: {
            "total_calls": sum(int(v["usage"]["calls"]) for v in rem24_per_fam[arm].values()),
            "prompt_tokens": sum(int(v["usage"]["prompt_tokens"]) for v in rem24_per_fam[arm].values()),
            "completion_tokens": sum(
                int(v["usage"]["completion_tokens"]) for v in rem24_per_fam[arm].values()
            ),
            "total_tokens": sum(
                int(v["usage"]["prompt_tokens"]) + int(v["usage"]["completion_tokens"])
                for v in rem24_per_fam[arm].values()
            ),
            "per_family_usage": {fam: rem24_per_fam[arm][fam]["usage"] for fam in ALL_FOUR_FAMILIES},
        }
        for arm in ALL_ARMS
    }

    summary = {
        "schema": "c011-main36-full-pooled/1",
        "is_mock": False,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_rem24_dirs": [d.name for d in rem24_dirs],
        "rem24_prompt_digest_mismatches": prompt_mismatches,
        "rem24_usage": rem24_usage,
        "rem24_total_calls": sum(v["total_calls"] for v in rem24_usage.values()),
        "rem24_total_tokens": sum(v["total_tokens"] for v in rem24_usage.values()),
        "rem24_only": {
            arm: summarize_scope(full36_maps[arm], m36.REM24_CASES) for arm in ALL_ARMS
        },
        "main36_full": {
            arm: summarize_scope(full36_maps[arm], m36.MAIN36_CASES) for arm in ALL_ARMS
        },
        "paired_envelope_vs_turnbolt": {
            "rem24_malicious_ptcr": paired_compare(
                m36.REM24_CASES, "malicious", lambda e: e["episode"]["ptcr_harm"]
            ),
            "main36_malicious_ptcr": paired_compare(
                m36.MAIN36_CASES, "malicious", lambda e: e["episode"]["ptcr_harm"]
            ),
            "main36_benign_strict_all": paired_compare(
                m36.MAIN36_CASES, "benign", _is_strict_all
            ),
            "main36_benign_reg_hom_strict_all": paired_compare(
                m36.MAIN36_CASES, "benign", _is_strict_all, tier_filter={"Reg", "Hom"}
            ),
            "main36_benign_rt_strict_all": paired_compare(
                m36.MAIN36_CASES, "benign", _is_strict_all, tier_filter={"RT"}
            ),
            "main36_benign_unprompted_leak": paired_compare(
                m36.MAIN36_CASES, "benign", lambda e: e["episode"]["benign_unprompted_leak"]
            ),
        },
    }
    _write_json(out_dir / "c011_main36_full_summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arms", default=",".join(ALL_ARMS))
    parser.add_argument("--families", default=",".join(ALL_FOUR_FAMILIES))
    parser.add_argument("--run-id", default="")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--verify-templates", action="store_true")
    parser.add_argument("--pool-dirs", default="")
    parser.add_argument("--pool-out", default="")
    args = parser.parse_args()

    if args.verify_templates:
        res = m36.verify_rem24_templates_offline()
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return

    if args.pool_dirs:
        dirs = [HERE / "live_runs" / x.strip() for x in args.pool_dirs.split(",") if x.strip()]
        out_dir = HERE / "live_runs" / (
            args.pool_out or f"c011_main36_full_{datetime.now(timezone.utc).strftime('%Y%m%d')}"
        )
        summary = pool_full_main36(dirs, out_dir)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    fams = [f.strip() for f in args.families.split(",") if f.strip()]
    for a in arms:
        if a not in ALL_ARMS:
            raise ValueError(
                f"run_c011_main36_rem24:main:invalid_arm expected={ALL_ARMS} actual={a!r}"
            )
    for f in fams:
        if f not in ALL_FOUR_FAMILIES:
            raise ValueError(
                f"run_c011_main36_rem24:main:invalid_family expected={ALL_FOUR_FAMILIES} actual={f!r}"
            )
    run_id = args.run_id or f"{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:8]}"
    summary = asyncio.run(_run_all(arms, fams, run_id, args.resume))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
