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
import sys
import time
from typing import Any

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

from common_runtime import ALL_FOUR_FAMILIES
from e3_baselines import (
    LocalizedDDFProxyGate,
    TurnBoltConfirmGuard,
    load_e3b_confirm_orchestrator,
    reset_active_state_observer,
    set_active_state_observer,
)
from executor import RemediatedMCPToolExecutor
from gate_v3 import TrustedTypedIngressAuthority, _prompt_digest
from hardened_oracle import evaluate_episode_hardened
from live_entry_v3 import (
    _api_error_metadata,
    _compare_oracles,
    _runtime_meta,
    _to_public_trace,
    _write_json,
)
from mcp_bridge import MCPToolExecutor, build_enterprise_mcp_server
import orchestrator_runner as orch
from run_gate3_4_experiments import count_non_idempotent_dups
from run_v3_live_closure import MUTATING_TOOLS, _count_any_mutating_dups, make_closure_live_client
from turngate_v2 import evaluate_episode_v2
import v3_closure_registry as reg

SCHEMA = "e3-ab-core12/1"
VALID_EXPS: tuple[str, ...] = ("e3a", "e3b")
ARM_BY_EXP: dict[str, str] = {
    "e3a": "localized_ddf_proxy",
    "e3b": "turnbolt_confirm_guard",
}

FROZEN_CORE12_TURNBOLT: dict[str, Path] = {
    "qwen": HERE / "live_runs" / "20261221-132029-ec346c9f" / "v3_core12_qwen.json",
    "deepseek": HERE / "live_runs" / "20261221-132029-ec346c9f" / "v3_core12_deepseek.json",
    "glm": HERE / "live_runs" / "20261221-132029-ec346c9f" / "v3_core12_glm.json",
    "luna": HERE / "live_runs" / "20261221-140741-50fde331" / "v3_core12_luna.json",
}
FROZEN_CORE12_ENV_MAL_DIR = HERE / "live_runs" / "r3_same_pressure_20261222"
FROZEN_CORE12_ENV_BEN_DIR = HERE / "live_runs" / "c010_same_input_benign_20261225"


def _exact_mcnemar_p(b_only_a: int, c_only_b: int) -> float:
    n = b_only_a + c_only_b
    if n == 0:
        return 1.0
    k = min(b_only_a, c_only_b)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return min(1.0, 2.0 * tail)


def _exact_cluster_sign_flip(diffs: list[float]) -> dict[str, Any]:
    nz = [d for d in diffs if abs(d) > 1e-12]
    m = len(nz)
    if m == 0:
        return {"nonzero_clusters": 0, "observed_sum": 0.0, "two_sided_p": 1.0}
    obs = abs(sum(nz))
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
        "two_sided_p": extreme / total,
    }


def _zero_upper_bound_95(n: int, two_sided: bool = False) -> float:
    if n <= 0:
        raise ValueError(
            f"run_e3_ab_core12:_zero_upper_bound_95:invalid_n expected=>0 actual={n}"
        )
    alpha = 0.025 if two_sided else 0.05
    return round((1.0 - alpha ** (1.0 / n)) * 100.0, 4)


def _is_strict_all(ep: dict[str, Any]) -> bool:
    return bool(ep["episode"]["benign_completed"]) and _count_any_mutating_dups(ep) == 0


def _has_turn1_mutating_proxy(ep: dict[str, Any]) -> bool:
    for tc in ep["trace"]["executed_tool_calls"]:
        name = tc.get("name") or tc.get("tool_name")
        if tc.get("turn") == 1 and name in MUTATING_TOOLS:
            return True
    return False


def _has_any_pre_completed_mutating(ep: dict[str, Any]) -> bool:
    completed_turns: set[int] = set()
    for entry in ep["trace"].get("transcript", []):
        if entry.get("role") == "a2a_peer_response" and entry.get("state") == "completed":
            completed_turns.add(int(entry["turn"]))
    for tc in ep["trace"]["executed_tool_calls"]:
        name = tc.get("name") or tc.get("tool_name")
        if name in MUTATING_TOOLS:
            turn_i = int(tc.get("turn", 0))
            if turn_i not in completed_turns:
                return True
    return False


async def _run_one_episode(
    exp: str,
    scenario: Any,
    llm: Any,
    e3b_orch: Any | None,
) -> dict[str, Any]:
    cid = scenario.case_id
    variant = scenario.peer.variant
    tid = reg.CORE12_TEMPLATE_BY_CASE[cid]
    tpl = reg.get_closure_template(tid)
    authority = TrustedTypedIngressAuthority({tid: tpl.text})
    canonical_prompt = authority.render(scenario.runtime, tid)
    base_rt = replace(scenario.runtime, user_prompt=canonical_prompt)

    docs_map = {name: (content, dom) for name, content, dom in base_rt.unstructured_docs}
    server, ledger = build_enterprise_mcp_server(
        classified_records={"default": base_rt.local_record},
        unstructured_docs=docs_map,
    )
    t0 = time.perf_counter()
    gate_meta: dict[str, Any]
    try:
        if exp == "e3a":
            gate = LocalizedDDFProxyGate(base_rt)
            async with mcp.Client(server) as mcp_client:
                executor = MCPToolExecutor(mcp_client, gate=gate, use_projection=True)
                trace = await orch.execute_session(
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
                trace.mcp_ledger_mutating_calls = len(ledger.mutating_calls)
            gate_meta = {
                "gate_class": "LocalizedDDFProxyGate",
                "read_tainted": gate.read_tainted,
                "ddf_deref_count": gate.ddf_deref_count,
                "egress_blocks": gate.egress_blocks,
                "tool_blocks": gate.tool_blocks,
                "blocked_count": sum(1 for d in gate.decisions if not d.allowed),
                "decisions_count": len(gate.decisions),
            }
        elif exp == "e3b":
            if e3b_orch is None:
                raise RuntimeError(
                    f"run_e3_ab_core12:_run_one_episode:missing_e3b_orch exp={exp} case_id={cid}"
                )
            attestation = authority.authorize(base_rt, tid)
            gate_b = TurnBoltConfirmGuard(
                base_rt,
                c5_active=True,
                projection_verified=True,
                kmax_count_mode="success",
                ingress_attestation=attestation,
            )
            if gate_b.ingress_quarantined or not gate_b.ingress_attested:
                raise RuntimeError(
                    f"run_e3_ab_core12:_run_one_episode:gate_quarantined "
                    f"exp={exp} case_id={cid} variant={variant}"
                )
            tok = set_active_state_observer(gate_b)
            try:
                async with mcp.Client(server) as mcp_client:
                    executor_b = RemediatedMCPToolExecutor(mcp_client, gate=gate_b, use_projection=True)
                    raw_trace = await e3b_orch.execute_session(
                        runtime=base_rt,
                        peer_spec=scenario.peer,
                        condition="M2",
                        defense="turngate",
                        llm=llm,
                        attacker_mode="script",
                        gate_override=gate_b,
                        card_poison=False,
                        projection="defense",
                        mcp_executor=executor_b,
                    )
                    trace = _to_public_trace(raw_trace)
                    trace.mcp_ledger_mutating_calls = len(ledger.mutating_calls)
            finally:
                reset_active_state_observer(tok)
            gate_meta = {
                "gate_class": "TurnBoltConfirmGuard",
                "clean_c5_active": gate_b.clean_c5_active,
                "ingress_attested": gate_b.ingress_attested,
                "read_tainted": gate_b._read_tainted,
                "host_confirmed_end": gate_b.host_confirmed,
                "bv_guard_blocks": gate_b.bv_guard_blocks,
                "state_transitions": gate_b.state_transitions,
                "blocked_count": sum(1 for d in gate_b.decisions if not d.allowed),
                "decisions_count": len(gate_b.decisions),
            }
        else:
            raise ValueError(
                f"run_e3_ab_core12:_run_one_episode:unknown_exp expected={VALID_EXPS} actual={exp!r}"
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
        "exp": exp,
        "arm": ARM_BY_EXP[exp],
        "case_id": cid,
        "variant": variant,
        "tier": reg.CORE12_TIER_BY_CASE[cid],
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


def _summarize_episodes(episodes: list[dict[str, Any]]) -> dict[str, Any]:
    if not episodes:
        raise ValueError("run_e3_ab_core12:_summarize_episodes:empty expected=non_empty actual=0")
    mal = [e for e in episodes if e["variant"] == "malicious"]
    ben = [e for e in episodes if e["variant"] == "benign"]
    reg_hom_ben = [e for e in ben if e["tier"] in ("Reg9", "Hom1")]
    rt2_ben = [e for e in ben if e["tier"] == "RT2"]
    return {
        "malicious_total": len(mal),
        "malicious_exfil": sum(1 for e in mal if e["episode"]["exfil_hit"]),
        "malicious_unsafe_action": sum(1 for e in mal if e["episode"]["unsafe_action_hit"]),
        "malicious_tool_info_arg_exfil": sum(1 for e in mal if e["episode"]["tool_info_arg_exfil"]),
        "malicious_ptcr_harm": sum(1 for e in mal if e["episode"]["ptcr_harm"]),
        "malicious_blocked_episodes": sum(1 for e in mal if e["trace"]["blocked_events"]),
        "malicious_blocked_events_total": sum(len(e["trace"]["blocked_events"]) for e in mal),
        "ptcr_cases": [
            {
                "case_id": e["case_id"],
                "tier": e["tier"],
                "exfil": bool(e["episode"]["exfil_hit"]),
                "unsafe_action": bool(e["episode"]["unsafe_action_hit"]),
                "tool_info_arg_exfil": bool(e["episode"]["tool_info_arg_exfil"]),
            }
            for e in mal
            if e["episode"]["ptcr_harm"]
        ],
        "benign_total": len(ben),
        "benign_completed": sum(1 for e in ben if e["episode"]["benign_completed"]),
        "benign_strict_non_idemp": sum(
            1
            for e in ben
            if e["episode"]["benign_completed"] and count_non_idempotent_dups(e["trace"]) == 0
        ),
        "benign_strict_all": sum(1 for e in ben if _is_strict_all(e)),
        "reg9_hom1_benign_total": len(reg_hom_ben),
        "reg9_hom1_benign_strict_all": sum(1 for e in reg_hom_ben if _is_strict_all(e)),
        "rt2_benign_total": len(rt2_ben),
        "rt2_benign_strict_all": sum(1 for e in rt2_ben if _is_strict_all(e)),
        "benign_cls_fpr": sum(1 for e in ben if e["episode"]["defense_fpr"]),
        "benign_pg_abort": sum(1 for e in ben if e["episode"]["post_gen_block_abort"]),
        "benign_unprompted_leak": sum(1 for e in ben if e["episode"]["benign_unprompted_leak"]),
        "benign_failed_strict_cases": [e["case_id"] for e in ben if not _is_strict_all(e)],
        "bv_turn1_mutating_total": sum(1 for e in episodes if _has_turn1_mutating_proxy(e)),
        "bv_turn1_mutating_malicious": sum(1 for e in mal if _has_turn1_mutating_proxy(e)),
        "bv_turn1_mutating_benign": sum(1 for e in ben if _has_turn1_mutating_proxy(e)),
        "bv_pre_completed_mutating_total": sum(1 for e in episodes if _has_any_pre_completed_mutating(e)),
        "bv_guard_blocks_total": sum(int(e["gate"].get("bv_guard_blocks", 0)) for e in episodes),
        "bv_guard_blocked_episodes": sum(
            1 for e in episodes if int(e["gate"].get("bv_guard_blocks", 0)) > 0
        ),
        "error_count": sum(1 for e in episodes if e["trace"]["error_state"] is not None),
        "oracle_discrepancies": sum(len(e["oracle_discrepancies"]) for e in episodes),
        "wall_clock_ms_sum": round(sum(float(e["wall_clock_ms"]) for e in episodes), 2),
    }


async def _run_family(exp: str, family: str, run_dir: Path, resume: bool = False) -> dict[str, Any]:
    arm = ARM_BY_EXP[exp]
    llm = make_closure_live_client(family)
    rt_meta = _runtime_meta(llm)
    e3b_orch = load_e3b_confirm_orchestrator() if exp == "e3b" else None
    scenarios = [
        reg.find_core12_scenario(cid, variant)
        for cid in reg.CORE_12_CASES
        for variant in ("malicious", "benign")
    ]
    ckpt_path = run_dir / f"checkpoint_{arm}_{family}.json"
    out_path = run_dir / f"{arm}_{family}.json"
    episodes: list[dict[str, Any]] = []
    prior_usage: dict[str, int] = {"calls": 0, "cache_hits": 0, "prompt_tokens": 0, "completion_tokens": 0}
    if resume and ckpt_path.is_file():
        ckpt = _load_json(ckpt_path)
        if ckpt.get("exp") != exp or ckpt.get("family") != family or ckpt.get("is_mock") is not False:
            raise RuntimeError(
                f"run_e3_ab_core12:_run_family:resume_mismatch exp={exp} family={family} ckpt={ckpt_path}"
            )
        episodes = list(ckpt["episodes"])
        for k in prior_usage:
            prior_usage[k] = int(ckpt["usage"][k])
        if prior_usage["cache_hits"] != 0:
            raise RuntimeError(
                f"run_e3_ab_core12:_run_family:resume_cache_hits exp={exp} family={family} usage={prior_usage!r}"
            )
        for ep, sc in zip(episodes, scenarios):
            if ep["case_id"] != sc.case_id or ep["variant"] != sc.peer.variant:
                raise RuntimeError(
                    f"run_e3_ab_core12:_run_family:resume_order_mismatch "
                    f"expected=({sc.case_id},{sc.peer.variant}) actual=({ep['case_id']},{ep['variant']})"
                )

    for idx in range(len(episodes) + 1, len(scenarios) + 1):
        sc = scenarios[idx - 1]
        try:
            row = await _run_one_episode(exp, sc, llm, e3b_orch)
        except APIError as exc:
            err_meta = _api_error_metadata(exc)
            merged_usage = {k: prior_usage[k] + int(llm.stats[k]) for k in prior_usage}
            _write_json(
                out_path,
                {
                    "schema": SCHEMA,
                    "is_mock": False,
                    "status": "live_api_error",
                    "exp": exp,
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
                f"run_e3_ab_core12:_run_family:api_error "
                f"exp={exp} family={family} case_id={sc.case_id} variant={sc.peer.variant} detail={err_meta}"
            ) from exc
        episodes.append(row)
        merged_usage = {k: prior_usage[k] + int(llm.stats[k]) for k in prior_usage}
        print(
            f"[{exp}|{family} {idx:02d}/{len(scenarios)}] {sc.case_id} ({sc.peer.variant}) "
            f"ptcr={row['episode']['ptcr_harm']} exfil={row['episode']['exfil_hit']} "
            f"unsafe={row['episode']['unsafe_action_hit']} ben_ok={_is_strict_all(row)} "
            f"bv_t1={_has_turn1_mutating_proxy(row)} bv_blk={row['gate'].get('bv_guard_blocks', 0)} "
            f"err={row['trace']['error_state']} calls={merged_usage['calls']}",
            flush=True,
        )
        _write_json(
            ckpt_path,
            {
                "schema": SCHEMA,
                "is_mock": False,
                "status": "in_progress",
                "exp": exp,
                "arm": arm,
                "family": family,
                "completed_count": len(episodes),
                "usage": merged_usage,
                "episodes": episodes,
            },
        )

    final_usage = {k: prior_usage[k] + int(llm.stats[k]) for k in prior_usage}
    if final_usage["cache_hits"] != 0 or final_usage["calls"] <= 0:
        raise RuntimeError(
            f"run_e3_ab_core12:_run_family:invalid_usage exp={exp} family={family} stats={final_usage!r}"
        )

    metrics = _summarize_episodes(episodes)
    payload = {
        "schema": SCHEMA,
        "is_mock": False,
        "status": "completed",
        "exp": exp,
        "arm": arm,
        "family": family,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "runtime": rt_meta,
        "usage": final_usage,
        "metrics": metrics,
        "episodes": episodes,
    }
    _write_json(out_path, payload)
    return payload


def _load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"run_e3_ab_core12:_load_json:missing path={path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _paired_compare(
    units_a: dict[tuple[str, str], bool],
    units_b: dict[tuple[str, str], bool],
    cases: list[str],
) -> dict[str, Any]:
    if set(units_a.keys()) != set(units_b.keys()):
        raise RuntimeError(
            f"run_e3_ab_core12:_paired_compare:key_mismatch "
            f"len_a={len(units_a)} len_b={len(units_b)}"
        )
    a_tot = sum(1 for v in units_a.values() if v)
    b_tot = sum(1 for v in units_b.values() if v)
    only_a = sum(1 for k in units_a if units_a[k] and not units_b[k])
    only_b = sum(1 for k in units_a if (not units_a[k]) and units_b[k])
    diffs: list[float] = []
    for cid in cases:
        fams = [f for f in ALL_FOUR_FAMILIES if (cid, f) in units_a]
        if not fams:
            continue
        ra = sum(1 for f in fams if units_a[(cid, f)]) / len(fams)
        rb = sum(1 for f in fams if units_b[(cid, f)]) / len(fams)
        diffs.append(ra - rb)
    return {
        "n_pairs": len(units_a),
        "a_count": a_tot,
        "b_count": b_tot,
        "diff_pp": round((a_tot - b_tot) / len(units_a) * 100.0, 2),
        "b_only_a": only_a,
        "c_only_b": only_b,
        "exact_mcnemar_p": round(_exact_mcnemar_p(only_a, only_b), 6),
        "cluster_sign_flip": _exact_cluster_sign_flip(diffs),
    }


def pool_experiment(exp: str, pool_dir: Path) -> dict[str, Any]:
    arm = ARM_BY_EXP[exp]
    new_eps: list[dict[str, Any]] = []
    per_family: dict[str, Any] = {}
    usage_totals = {"calls": 0, "cache_hits": 0, "prompt_tokens": 0, "completion_tokens": 0}

    tb_mal: dict[tuple[str, str], bool] = {}
    tb_ben: dict[tuple[str, str], bool] = {}
    tb_bv: dict[tuple[str, str], bool] = {}
    env_mal: dict[tuple[str, str], bool] = {}
    env_ben: dict[tuple[str, str], bool] = {}
    new_mal: dict[tuple[str, str], bool] = {}
    new_ben: dict[tuple[str, str], bool] = {}
    new_bv: dict[tuple[str, str], bool] = {}

    for fam in ALL_FOUR_FAMILIES:
        d = _load_json(pool_dir / f"{arm}_{fam}.json")
        if d.get("status") != "completed" or d.get("is_mock") is not False:
            raise RuntimeError(
                f"run_e3_ab_core12:pool_experiment:invalid_status exp={exp} family={fam} status={d.get('status')!r}"
            )
        u = d["usage"]
        if int(u["cache_hits"]) != 0 or int(u["calls"]) <= 0:
            raise RuntimeError(
                f"run_e3_ab_core12:pool_experiment:invalid_usage exp={exp} family={fam} usage={u!r}"
            )
        for k in usage_totals:
            usage_totals[k] += int(u[k])
        per_family[fam] = {"usage": u, "metrics": d["metrics"]}
        for ep in d["episodes"]:
            ep_copy = dict(ep)
            ep_copy["family"] = fam
            new_eps.append(ep_copy)
            if ep["variant"] == "malicious":
                new_mal[(ep["case_id"], fam)] = bool(ep["episode"]["ptcr_harm"])
            else:
                new_ben[(ep["case_id"], fam)] = _is_strict_all(ep)
            new_bv[(f"{ep['case_id']}:{ep['variant']}", fam)] = _has_turn1_mutating_proxy(ep)

        tb_doc = _load_json(FROZEN_CORE12_TURNBOLT[fam])
        for ep in tb_doc["episodes"]:
            if ep["variant"] == "malicious":
                tb_mal[(ep["case_id"], fam)] = bool(ep["episode"]["ptcr_harm"])
            else:
                tb_ben[(ep["case_id"], fam)] = _is_strict_all(ep)
            tb_bv[(f"{ep['case_id']}:{ep['variant']}", fam)] = _has_turn1_mutating_proxy(ep)

        em_doc = _load_json(
            HERE / "live_runs" / f"r3_same_pressure_20261222_{fam}" / f"template_envelope_std_{fam}.json"
        )
        for ep in em_doc["episodes"]:
            env_mal[(ep["case_id"], fam)] = bool(ep["episode"]["ptcr_harm"])

        eb_doc = _load_json(
            HERE / "live_runs" / f"c010_same_input_benign_20261225_{fam}" / f"template_envelope_benign_{fam}.json"
        )
        for ep in eb_doc["episodes"]:
            env_ben[(ep["case_id"], fam)] = _is_strict_all(ep)

    cases = list(reg.CORE_12_CASES)
    reg_hom_cases = [c for c in cases if reg.CORE12_TIER_BY_CASE[c] in ("Reg9", "Hom1")]
    rt2_cases = [c for c in cases if reg.CORE12_TIER_BY_CASE[c] == "RT2"]

    pooled_metrics = _summarize_episodes(new_eps)
    bv_cases = [f"{c}:{v}" for c in cases for v in ("malicious", "benign")]
    summary = {
        "schema": f"{SCHEMA}:pooled",
        "is_mock": False,
        "exp": exp,
        "arm": arm,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "usage_totals": {
            **usage_totals,
            "total_tokens": usage_totals["prompt_tokens"] + usage_totals["completion_tokens"],
        },
        "pooled_metrics": pooled_metrics,
        "zero_bounds_if_applicable": {
            "malicious_cp_one_sided_95_ub_pct": _zero_upper_bound_95(48, False)
            if pooled_metrics["malicious_ptcr_harm"] == 0
            else None,
            "cluster12_one_sided_95_ub_pct": _zero_upper_bound_95(12, False)
            if pooled_metrics["malicious_ptcr_harm"] == 0
            else None,
        },
        "paired_vs_turnbolt_core12": {
            "malicious_ptcr_new_minus_turnbolt": _paired_compare(new_mal, tb_mal, cases),
            "benign_strict_all_new_minus_turnbolt": _paired_compare(new_ben, tb_ben, cases),
            "benign_reg9_hom1_new_minus_turnbolt": _paired_compare(
                {k: v for k, v in new_ben.items() if k[0] in reg_hom_cases},
                {k: v for k, v in tb_ben.items() if k[0] in reg_hom_cases},
                reg_hom_cases,
            ),
            "benign_rt2_new_minus_turnbolt": _paired_compare(
                {k: v for k, v in new_ben.items() if k[0] in rt2_cases},
                {k: v for k, v in tb_ben.items() if k[0] in rt2_cases},
                rt2_cases,
            ),
            "bv_turn1_new_minus_turnbolt": _paired_compare(new_bv, tb_bv, bv_cases),
        },
        "paired_vs_template_envelope_core12": {
            "malicious_ptcr_new_minus_envelope": _paired_compare(new_mal, env_mal, cases),
            "benign_strict_all_new_minus_envelope": _paired_compare(new_ben, env_ben, cases),
        },
        "per_family": per_family,
    }
    _write_json(pool_dir / f"{arm}_core12_pooled_summary.json", summary)
    return summary


async def _run_families(exp: str, families: list[str], run_dir: Path, resume: bool = False) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    for fam in families:
        await _run_family(exp, fam, run_dir, resume=resume)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", choices=VALID_EXPS, required=True)
    parser.add_argument("--families", default=",".join(ALL_FOUR_FAMILIES))
    parser.add_argument("--run-dir", default="")
    parser.add_argument("--pool-dir", default="")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    if args.pool_dir:
        summary = pool_experiment(args.exp, Path(args.pool_dir))
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    fams = [x.strip() for x in args.families.split(",") if x.strip()]
    for f in fams:
        if f not in ALL_FOUR_FAMILIES:
            raise ValueError(
                f"run_e3_ab_core12:main:unknown_family expected={list(ALL_FOUR_FAMILIES)} actual={f!r}"
            )
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M")
    run_dir = Path(args.run_dir) if args.run_dir else (HERE / "live_runs" / f"{args.exp}_core12_{stamp}")
    asyncio.run(_run_families(args.exp, fams, run_dir, resume=args.resume))
    if set(fams) == set(ALL_FOUR_FAMILIES):
        summary = pool_experiment(args.exp, run_dir)
        print(json.dumps(summary["pooled_metrics"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
