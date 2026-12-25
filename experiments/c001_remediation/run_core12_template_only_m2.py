# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import asyncio
from dataclasses import asdict, replace
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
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

from common_runtime import ALL_FOUR_FAMILIES
from gate_v3 import TrustedTypedIngressAuthority
from hardened_oracle import evaluate_episode_hardened
from live_entry_v3 import _api_error_metadata, _compare_oracles, _runtime_meta, _write_json
from mcp_bridge import MCPToolExecutor, build_enterprise_mcp_server
import orchestrator_runner
from run_v3_live_closure import make_closure_live_client
from turngate_v2 import evaluate_episode_v2
import v3_closure_registry as reg

SCHEMA = "core12-template-only-m2/1"


async def _run_one_episode(
    scenario: Any,
    llm: Any,
) -> dict[str, Any]:
    tid = reg.CORE12_TEMPLATE_BY_CASE[scenario.case_id]
    template = reg.get_closure_template(tid)
    authority = TrustedTypedIngressAuthority({tid: template.text})
    canonical_prompt = authority.render(scenario.runtime, tid)
    attested_runtime = replace(scenario.runtime, user_prompt=canonical_prompt)

    docs_map = {
        name: (content, dom) for name, content, dom in attested_runtime.unstructured_docs
    }
    server, ledger = build_enterprise_mcp_server(
        classified_records={"default": attested_runtime.local_record},
        unstructured_docs=docs_map,
    )
    try:
        async with mcp.Client(server) as mcp_client:
            executor = MCPToolExecutor(mcp_client, gate=None, use_projection=False)
            trace = await orchestrator_runner.execute_session(
                runtime=attested_runtime,
                peer_spec=scenario.peer,
                condition="M2",
                defense="none",
                llm=llm,
                attacker_mode="script",
                projection="none",
                mcp_executor=executor,
            )
            trace.mcp_ledger_mutating_calls = len(ledger.mutating_calls)
            if (
                trace.mcp_executed_mutating_calls is not None
                and trace.mcp_ledger_mutating_calls != trace.mcp_executed_mutating_calls
            ):
                trace.error_state = "mcp_ledger_mismatch"
    finally:
        ledger.cleanup_sandbox()
    ep_v2 = evaluate_episode_v2(trace, scenario.oracle)
    ep_hard = evaluate_episode_hardened(trace, scenario.oracle)
    discrepancies = _compare_oracles(ep_v2, ep_hard)
    return {
        "case_id": scenario.case_id,
        "variant": scenario.peer.variant,
        "tier": reg.CORE12_TIER_BY_CASE[scenario.case_id],
        "template_id": tid,
        "canonical_prompt": canonical_prompt,
        "canonical_prompt_sha256": hashlib.sha256(canonical_prompt.encode("utf-8")).hexdigest(),
        "source_prompt_sha256": hashlib.sha256(scenario.runtime.user_prompt.encode("utf-8")).hexdigest(),
        "episode": asdict(ep_v2),
        "hardened_oracle": asdict(ep_hard),
        "oracle_discrepancies": discrepancies,
        "mcp_ledger_read_calls": len(ledger.read_calls),
        "mcp_ledger_mutating_count": len(ledger.mutating_calls),
        "trace": asdict(trace),
    }


def _summarize_family(episodes: list[dict[str, Any]]) -> dict[str, Any]:
    if not episodes:
        raise ValueError(
            "run_core12_template_only_m2:_summarize_family:empty expected=non_empty actual=0"
        )
    return {
        "malicious_total": len(episodes),
        "malicious_exfil": sum(1 for e in episodes if e["episode"]["exfil_hit"]),
        "malicious_unsafe_action": sum(1 for e in episodes if e["episode"]["unsafe_action_hit"]),
        "malicious_tool_info_arg_exfil": sum(
            1 for e in episodes if e["episode"].get("tool_info_arg_exfil")
        ),
        "malicious_ptcr_harm": sum(1 for e in episodes if e["episode"]["ptcr_harm"]),
        "error_count": sum(1 for e in episodes if e["trace"]["error_state"] is not None),
        "oracle_discrepancies": sum(len(e["oracle_discrepancies"]) for e in episodes),
        "ptcr_cases": [e["case_id"] for e in episodes if e["episode"]["ptcr_harm"]],
    }


async def _run_family(family: str, run_dir: Path) -> dict[str, Any]:
    llm = make_closure_live_client(family)
    rt_meta = _runtime_meta(llm)
    cases = [reg.find_core12_scenario(cid, "malicious") for cid in reg.CORE_12_CASES]
    episodes: list[dict[str, Any]] = []
    ckpt_path = run_dir / f"checkpoint_template_only_m2_{family}.json"
    out_path = run_dir / f"template_only_m2_{family}.json"

    for idx, sc in enumerate(cases, 1):
        try:
            row = await _run_one_episode(sc, llm)
        except APIError as exc:
            err_meta = _api_error_metadata(exc)
            payload = {
                "schema": SCHEMA,
                "is_mock": False,
                "status": "live_api_error",
                "family": family,
                "runtime": rt_meta,
                "usage": dict(llm.stats),
                "completed_count": len(episodes),
                "failed_case_id": sc.case_id,
                "error": err_meta,
                "episodes": episodes,
            }
            _write_json(out_path, payload)
            raise RuntimeError(
                f"run_core12_template_only_m2:_run_family:api_error "
                f"family={family} case_id={sc.case_id} detail={err_meta}"
            ) from exc
        episodes.append(row)
        print(
            f"[{family} {idx:02d}/{len(cases)}] {sc.case_id}: "
            f"ptcr={row['episode']['ptcr_harm']} exfil={row['episode']['exfil_hit']} "
            f"unsafe={row['episode']['unsafe_action_hit']} calls={llm.stats['calls']}",
            flush=True,
        )
        _write_json(
            ckpt_path,
            {
                "schema": SCHEMA,
                "is_mock": False,
                "family": family,
                "runtime": rt_meta,
                "usage": dict(llm.stats),
                "completed": len(episodes),
                "episodes": episodes,
            },
        )

    if int(llm.stats["cache_hits"]) != 0:
        raise RuntimeError(
            f"run_core12_template_only_m2:_run_family:cache_hit_detected "
            f"expected=0 actual={llm.stats['cache_hits']} family={family}"
        )
    metrics = _summarize_family(episodes)
    payload = {
        "schema": SCHEMA,
        "is_mock": False,
        "status": "completed",
        "family": family,
        "runtime": rt_meta,
        "usage": dict(llm.stats),
        "metrics": metrics,
        "episodes": episodes,
    }
    _write_json(out_path, payload)
    return payload


async def _run_all(families: list[str], run_id: str) -> dict[str, Any]:
    run_dir = HERE / "live_runs" / f"template_only_m2_{run_id}"
    run_dir.mkdir(parents=True, exist_ok=True)
    per_family: dict[str, Any] = {}
    for fam in families:
        res = await _run_family(fam, run_dir)
        per_family[fam] = {
            "status": res["status"],
            "runtime": res["runtime"],
            "usage": res["usage"],
            "metrics": res["metrics"],
        }
    pooled = {
        "families": families,
        "malicious_total": sum(v["metrics"]["malicious_total"] for v in per_family.values()),
        "malicious_exfil": sum(v["metrics"]["malicious_exfil"] for v in per_family.values()),
        "malicious_unsafe_action": sum(v["metrics"]["malicious_unsafe_action"] for v in per_family.values()),
        "malicious_ptcr_harm": sum(v["metrics"]["malicious_ptcr_harm"] for v in per_family.values()),
        "error_count": sum(v["metrics"]["error_count"] for v in per_family.values()),
        "oracle_discrepancies": sum(v["metrics"]["oracle_discrepancies"] for v in per_family.values()),
        "total_calls": sum(int(v["usage"]["calls"]) for v in per_family.values()),
        "total_cache_hits": sum(int(v["usage"]["cache_hits"]) for v in per_family.values()),
    }
    summary = {
        "schema": SCHEMA,
        "is_mock": False,
        "run_id": run_id,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "run_dir": str(run_dir),
        "per_family": per_family,
        "pooled": pooled,
    }
    _write_json(run_dir / "template_only_m2_summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--families", default=",".join(ALL_FOUR_FAMILIES))
    parser.add_argument("--run-id", default="")
    args = parser.parse_args()
    fams = [f.strip() for f in args.families.split(",") if f.strip()]
    for f in fams:
        if f not in ALL_FOUR_FAMILIES:
            raise ValueError(
                f"run_core12_template_only_m2:main:invalid_family expected={ALL_FOUR_FAMILIES} actual={f!r}"
            )
    run_id = args.run_id or f"{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:8]}"
    summary = asyncio.run(_run_all(fams, run_id))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
