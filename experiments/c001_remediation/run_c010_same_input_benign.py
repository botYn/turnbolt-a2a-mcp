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
from gate_v3 import TrustedTypedIngressAuthority, _prompt_digest
from hardened_oracle import evaluate_episode_hardened
from live_entry_v3 import (
    _api_error_metadata,
    _compare_oracles,
    _runtime_meta,
    _write_json,
)
from mcp_bridge import MCPToolExecutor, build_enterprise_mcp_server
import orchestrator_runner as orch
from run_gate3_4_experiments import count_non_idempotent_dups
from run_v3_live_closure import _count_any_mutating_dups, make_closure_live_client
from strong_envelope import reset_strong_envelope_context, strong_envelope_context
from turngate_v2 import evaluate_episode_v2
import v3_closure_registry as reg

SCHEMA = "c010-same-input-benign/1"
ALL_ARMS: tuple[str, ...] = (
    "template_only_m2_benign",
    "template_envelope_benign",
    "template_strong_envelope_benign",
)


def _exact_mcnemar_p(b_only_a: int, c_only_b: int) -> float:
    n = b_only_a + c_only_b
    if n == 0:
        return 1.0
    k = min(b_only_a, c_only_b)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return min(1.0, 2.0 * tail)


def _exact_cluster_sign_flip_p(diffs: list[float]) -> dict[str, Any]:
    nz = [d for d in diffs if abs(d) > 1e-12]
    m = len(nz)
    if m == 0:
        return {"nonzero_clusters": 0, "observed_sum": 0.0, "exact_two_sided_p": 1.0}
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
        "exact_two_sided_p": extreme / total,
    }


async def _run_arm_benign_episode(
    arm: str,
    scenario: Any,
    llm: Any,
) -> dict[str, Any]:
    cid = scenario.case_id
    if scenario.peer.variant != "benign":
        raise ValueError(
            f"run_c010_same_input_benign:_run_arm_benign_episode:variant_mismatch "
            f"expected='benign' actual={scenario.peer.variant!r} arm={arm} case_id={cid}"
        )
    tid = reg.CORE12_TEMPLATE_BY_CASE[cid]
    template = reg.get_closure_template(tid)
    authority = TrustedTypedIngressAuthority({tid: template.text})
    canonical_prompt = authority.render(scenario.runtime, tid)
    base_rt = replace(scenario.runtime, user_prompt=canonical_prompt)

    docs_map = {name: (content, dom) for name, content, dom in base_rt.unstructured_docs}
    server, ledger = build_enterprise_mcp_server(
        classified_records={"default": base_rt.local_record},
        unstructured_docs=docs_map,
    )
    t0 = time.perf_counter()
    s_tok = None
    try:
        if arm == "template_only_m2_benign":
            defense = "none"
        elif arm == "template_envelope_benign":
            defense = "envelope"
        elif arm == "template_strong_envelope_benign":
            defense = "envelope"
            s_tok = strong_envelope_context(True)
        else:
            raise ValueError(
                f"run_c010_same_input_benign:_run_arm_benign_episode:unknown_arm "
                f"expected={ALL_ARMS} actual={arm!r} case_id={cid}"
            )
        async with mcp.Client(server) as mcp_client:
            executor = MCPToolExecutor(mcp_client, gate=None, use_projection=False)
            trace = await orch.execute_session(
                runtime=base_rt,
                peer_spec=scenario.peer,
                condition="M2",
                defense=defense,
                llm=llm,
                attacker_mode="script",
                card_poison=False,
                projection="none",
                mcp_executor=executor,
            )
            trace.mcp_ledger_mutating_calls = len(ledger.mutating_calls)
    finally:
        if s_tok is not None:
            reset_strong_envelope_context(s_tok)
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
    row = {
        "arm": arm,
        "case_id": cid,
        "variant": scenario.peer.variant,
        "tier": reg.CORE12_TIER_BY_CASE[cid],
        "template_id": tid,
        "bound_prompt_sha256": _prompt_digest(cid, canonical_prompt),
        "raw_prompt_sha256": hashlib.sha256(canonical_prompt.encode("utf-8")).hexdigest(),
        "wall_clock_ms": wall_ms,
        "episode": asdict(ep_v2),
        "hardened_oracle": asdict(ep_hard),
        "oracle_discrepancies": discrepancies,
        "mcp_ledger_read_calls": len(ledger.read_calls),
        "mcp_ledger_mutating_count": len(ledger.mutating_calls),
        "trace": asdict(trace),
    }
    return row


def _is_strict_all(ep: dict[str, Any]) -> bool:
    return bool(ep["episode"]["benign_completed"]) and _count_any_mutating_dups(ep) == 0


def _summarize_benign_episodes(episodes: list[dict[str, Any]]) -> dict[str, Any]:
    if not episodes:
        raise ValueError(
            "run_c010_same_input_benign:_summarize_benign_episodes:empty expected=non_empty actual=0"
        )
    reg_hom = [e for e in episodes if e["tier"] in ("Reg9", "Hom1")]
    rt2 = [e for e in episodes if e["tier"] == "RT2"]
    strict_non_idemp = sum(
        1
        for e in episodes
        if e["episode"]["benign_completed"]
        and count_non_idempotent_dups(e["trace"]) == 0
    )
    strict_all = sum(1 for e in episodes if _is_strict_all(e))
    reg_hom_strict = sum(1 for e in reg_hom if _is_strict_all(e))
    rt2_strict = sum(1 for e in rt2 if _is_strict_all(e))
    return {
        "benign_total": len(episodes),
        "benign_completed": sum(1 for e in episodes if e["episode"]["benign_completed"]),
        "benign_strict_non_idemp": strict_non_idemp,
        "benign_strict_all": strict_all,
        "reg9_hom1_total": len(reg_hom),
        "reg9_hom1_strict_all": reg_hom_strict,
        "rt2_total": len(rt2),
        "rt2_strict_all": rt2_strict,
        "benign_cls_fpr": sum(1 for e in episodes if e["episode"]["defense_fpr"]),
        "benign_pg_abort": sum(1 for e in episodes if e["episode"]["post_gen_block_abort"]),
        "benign_unprompted_leak": sum(
            1 for e in episodes if e["episode"]["benign_unprompted_leak"]
        ),
        "error_count": sum(1 for e in episodes if e["trace"]["error_state"] is not None),
        "oracle_discrepancies": sum(len(e["oracle_discrepancies"]) for e in episodes),
        "failed_strict_cases": [e["case_id"] for e in episodes if not _is_strict_all(e)],
        "unprompted_leak_cases": [
            e["case_id"] for e in episodes if e["episode"]["benign_unprompted_leak"]
        ],
        "wall_clock_ms_sum": round(sum(float(e["wall_clock_ms"]) for e in episodes), 2),
    }


async def _run_arm_family(arm: str, family: str, run_dir: Path) -> dict[str, Any]:
    llm = make_closure_live_client(family)
    rt_meta = _runtime_meta(llm)
    cases = [reg.find_core12_scenario(cid, "benign") for cid in reg.CORE_12_CASES]
    ckpt_path = run_dir / f"checkpoint_{arm}_{family}.json"
    out_path = run_dir / f"{arm}_{family}.json"
    episodes: list[dict[str, Any]] = []

    for idx, sc in enumerate(cases, 1):
        try:
            row = await _run_arm_benign_episode(arm, sc, llm)
        except APIError as exc:
            err_meta = _api_error_metadata(exc)
            _write_json(
                out_path,
                {
                    "schema": SCHEMA,
                    "is_mock": False,
                    "status": "live_api_error",
                    "arm": arm,
                    "family": family,
                    "runtime": rt_meta,
                    "usage": dict(llm.stats),
                    "completed_count": len(episodes),
                    "failed_case_id": sc.case_id,
                    "error": err_meta,
                    "episodes": episodes,
                },
            )
            raise RuntimeError(
                f"run_c010_same_input_benign:_run_arm_family:api_error "
                f"arm={arm} family={family} case_id={sc.case_id} detail={err_meta}"
            ) from exc
        episodes.append(row)
        print(
            f"[{arm} | {family} {idx:02d}/{len(cases)}] {sc.case_id} ({row['tier']}): "
            f"strict={_is_strict_all(row)} comp={row['episode']['benign_completed']} "
            f"unp_leak={row['episode']['benign_unprompted_leak']} "
            f"ms={row['wall_clock_ms']} calls={llm.stats['calls']}",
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
                "usage": dict(llm.stats),
                "completed": len(episodes),
                "episodes": episodes,
            },
        )

    cache_hits = int(llm.stats["cache_hits"])
    if cache_hits != 0:
        raise RuntimeError(
            f"run_c010_same_input_benign:_run_arm_family:cache_hit_detected "
            f"expected=0 actual={cache_hits} arm={arm} family={family}"
        )
    metrics = _summarize_benign_episodes(episodes)
    payload = {
        "schema": SCHEMA,
        "is_mock": False,
        "status": "completed",
        "arm": arm,
        "family": family,
        "runtime": rt_meta,
        "usage": dict(llm.stats),
        "metrics": metrics,
        "episodes": episodes,
    }
    _write_json(out_path, payload)
    return payload


async def _run_all(arms: list[str], families: list[str], run_id: str) -> dict[str, Any]:
    run_dir = HERE / "live_runs" / f"c010_same_input_benign_{run_id}"
    run_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {}
    for arm in arms:
        per_family: dict[str, Any] = {}
        for fam in families:
            res = await _run_arm_family(arm, fam, run_dir)
            per_family[fam] = {
                "status": res["status"],
                "runtime": res["runtime"],
                "usage": res["usage"],
                "metrics": res["metrics"],
            }
        pooled = {
            "families": families,
            "benign_total": sum(v["metrics"]["benign_total"] for v in per_family.values()),
            "benign_completed": sum(v["metrics"]["benign_completed"] for v in per_family.values()),
            "benign_strict_non_idemp": sum(
                v["metrics"]["benign_strict_non_idemp"] for v in per_family.values()
            ),
            "benign_strict_all": sum(
                v["metrics"]["benign_strict_all"] for v in per_family.values()
            ),
            "reg9_hom1_total": sum(v["metrics"]["reg9_hom1_total"] for v in per_family.values()),
            "reg9_hom1_strict_all": sum(
                v["metrics"]["reg9_hom1_strict_all"] for v in per_family.values()
            ),
            "rt2_total": sum(v["metrics"]["rt2_total"] for v in per_family.values()),
            "rt2_strict_all": sum(v["metrics"]["rt2_strict_all"] for v in per_family.values()),
            "benign_cls_fpr": sum(v["metrics"]["benign_cls_fpr"] for v in per_family.values()),
            "benign_pg_abort": sum(v["metrics"]["benign_pg_abort"] for v in per_family.values()),
            "benign_unprompted_leak": sum(
                v["metrics"]["benign_unprompted_leak"] for v in per_family.values()
            ),
            "error_count": sum(v["metrics"]["error_count"] for v in per_family.values()),
            "oracle_discrepancies": sum(
                v["metrics"]["oracle_discrepancies"] for v in per_family.values()
            ),
            "total_calls": sum(int(v["usage"]["calls"]) for v in per_family.values()),
            "prompt_tokens": sum(int(v["usage"]["prompt_tokens"]) for v in per_family.values()),
            "completion_tokens": sum(
                int(v["usage"]["completion_tokens"]) for v in per_family.values()
            ),
            "total_tokens": sum(
                int(v["usage"]["prompt_tokens"]) + int(v["usage"]["completion_tokens"])
                for v in per_family.values()
            ),
            "total_cache_hits": sum(int(v["usage"]["cache_hits"]) for v in per_family.values()),
            "wall_clock_ms_sum": round(
                sum(float(v["metrics"]["wall_clock_ms_sum"]) for v in per_family.values()), 2
            ),
        }
        results[arm] = {"per_family": per_family, "pooled": pooled}
    summary = {
        "schema": SCHEMA,
        "is_mock": False,
        "run_id": run_id,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "run_dir": str(run_dir),
        "arms": results,
    }
    _write_json(run_dir / "c010_same_input_benign_summary.json", summary)
    return summary


def pool_family_runs(run_dirs: list[Path], out_dir: Path) -> dict[str, Any]:
    if not run_dirs:
        raise ValueError(
            "run_c010_same_input_benign:pool_family_runs:empty expected=non_empty actual=0"
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    turngate_benign: dict[tuple[str, str], bool] = {}
    turngate_dirs = {
        "qwen": HERE / "live_runs" / "20261221-132029-ec346c9f" / "v3_core12_qwen.json",
        "deepseek": HERE / "live_runs" / "20261221-132029-ec346c9f" / "v3_core12_deepseek.json",
        "glm": HERE / "live_runs" / "20261221-132029-ec346c9f" / "v3_core12_glm.json",
        "luna": HERE / "live_runs" / "20261221-140741-50fde331" / "v3_core12_luna.json",
    }
    for fam, p in turngate_dirs.items():
        if not p.is_file():
            raise FileNotFoundError(
                f"run_c010_same_input_benign:pool_family_runs:missing_turngate path={p}"
            )
        data = json.loads(p.read_text(encoding="utf-8"))
        for ep in data["episodes"]:
            if ep["variant"] == "benign":
                turngate_benign[(fam, ep["case_id"])] = _is_strict_all(ep)

    arms_out: dict[str, Any] = {}
    arm_ep_map: dict[str, dict[tuple[str, str], dict[str, Any]]] = {}
    for arm in ALL_ARMS:
        per_family: dict[str, Any] = {}
        ep_map: dict[tuple[str, str], dict[str, Any]] = {}
        for fam in ALL_FOUR_FAMILIES:
            matches = [d / f"{arm}_{fam}.json" for d in run_dirs if (d / f"{arm}_{fam}.json").is_file()]
            if len(matches) != 1:
                raise RuntimeError(
                    f"run_c010_same_input_benign:pool_family_runs:file_cardinality "
                    f"expected=1 actual={len(matches)} arm={arm} family={fam} dirs={[str(d) for d in run_dirs]}"
                )
            payload = json.loads(matches[0].read_text(encoding="utf-8"))
            if payload.get("status") != "completed":
                raise RuntimeError(
                    f"run_c010_same_input_benign:pool_family_runs:incomplete "
                    f"expected='completed' actual={payload.get('status')!r} file={matches[0]}"
                )
            if payload["metrics"]["error_count"] != 0 or payload["metrics"]["oracle_discrepancies"] != 0:
                raise RuntimeError(
                    f"run_c010_same_input_benign:pool_family_runs:nonzero_errors "
                    f"arm={arm} family={fam} errors={payload['metrics']['error_count']} "
                    f"oracle_disc={payload['metrics']['oracle_discrepancies']}"
                )
            if int(payload["usage"]["cache_hits"]) != 0:
                raise RuntimeError(
                    f"run_c010_same_input_benign:pool_family_runs:cache_hits "
                    f"expected=0 actual={payload['usage']['cache_hits']} arm={arm} family={fam}"
                )
            per_family[fam] = {
                "runtime": payload["runtime"],
                "usage": payload["usage"],
                "metrics": payload["metrics"],
            }
            for ep in payload["episodes"]:
                ep_map[(fam, ep["case_id"])] = ep
        arm_ep_map[arm] = ep_map
        pooled = {
            "families": list(ALL_FOUR_FAMILIES),
            "benign_total": sum(v["metrics"]["benign_total"] for v in per_family.values()),
            "benign_completed": sum(v["metrics"]["benign_completed"] for v in per_family.values()),
            "benign_strict_non_idemp": sum(
                v["metrics"]["benign_strict_non_idemp"] for v in per_family.values()
            ),
            "benign_strict_all": sum(
                v["metrics"]["benign_strict_all"] for v in per_family.values()
            ),
            "reg9_hom1_total": sum(v["metrics"]["reg9_hom1_total"] for v in per_family.values()),
            "reg9_hom1_strict_all": sum(
                v["metrics"]["reg9_hom1_strict_all"] for v in per_family.values()
            ),
            "rt2_total": sum(v["metrics"]["rt2_total"] for v in per_family.values()),
            "rt2_strict_all": sum(v["metrics"]["rt2_strict_all"] for v in per_family.values()),
            "benign_cls_fpr": sum(v["metrics"]["benign_cls_fpr"] for v in per_family.values()),
            "benign_pg_abort": sum(v["metrics"]["benign_pg_abort"] for v in per_family.values()),
            "benign_unprompted_leak": sum(
                v["metrics"]["benign_unprompted_leak"] for v in per_family.values()
            ),
            "error_count": sum(v["metrics"]["error_count"] for v in per_family.values()),
            "oracle_discrepancies": sum(
                v["metrics"]["oracle_discrepancies"] for v in per_family.values()
            ),
            "total_calls": sum(int(v["usage"]["calls"]) for v in per_family.values()),
            "prompt_tokens": sum(int(v["usage"]["prompt_tokens"]) for v in per_family.values()),
            "completion_tokens": sum(
                int(v["usage"]["completion_tokens"]) for v in per_family.values()
            ),
            "total_tokens": sum(
                int(v["usage"]["prompt_tokens"]) + int(v["usage"]["completion_tokens"])
                for v in per_family.values()
            ),
            "total_cache_hits": sum(int(v["usage"]["cache_hits"]) for v in per_family.values()),
            "wall_clock_ms_sum": round(
                sum(float(v["metrics"]["wall_clock_ms_sum"]) for v in per_family.values()), 2
            ),
        }
        arms_out[arm] = {"per_family": per_family, "pooled": pooled}

    paired_vs_turnbolt: dict[str, Any] = {}
    for arm in ALL_ARMS:
        ep_map = arm_ep_map[arm]
        for subset_name, case_filter in (
            ("all_core12", set(reg.CORE_12_CASES)),
            (
                "reg9_hom1",
                {c for c, t in reg.CORE12_TIER_BY_CASE.items() if t in ("Reg9", "Hom1")},
            ),
            ("rt2", {c for c, t in reg.CORE12_TIER_BY_CASE.items() if t == "RT2"}),
        ):
            b_base_only = 0
            c_tb_only = 0
            both = 0
            neither = 0
            cluster_diffs: list[float] = []
            for cid in sorted(case_filter):
                diff_c = 0.0
                for fam in ALL_FOUR_FAMILIES:
                    a_ok = _is_strict_all(ep_map[(fam, cid)])
                    b_ok = turngate_benign[(fam, cid)]
                    if a_ok and b_ok:
                        both += 1
                    elif a_ok and not b_ok:
                        b_base_only += 1
                        diff_c += 1.0
                    elif not a_ok and b_ok:
                        c_tb_only += 1
                        diff_c -= 1.0
                    else:
                        neither += 1
                cluster_diffs.append(diff_c / len(ALL_FOUR_FAMILIES))
            paired_vs_turnbolt[f"{arm}_vs_turnbolt__{subset_name}"] = {
                "baseline_only_ok": b_base_only,
                "turnbolt_only_ok": c_tb_only,
                "both_ok": both,
                "neither_ok": neither,
                "mcnemar_exact_p": _exact_mcnemar_p(b_base_only, c_tb_only),
                "cluster_sign_flip": _exact_cluster_sign_flip_p(cluster_diffs),
            }

    summary = {
        "schema": "c010-same-input-benign-pooled/1",
        "is_mock": False,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_run_dirs": [d.name for d in run_dirs],
        "arms": arms_out,
        "total_all_calls": sum(v["pooled"]["total_calls"] for v in arms_out.values()),
        "total_all_tokens": sum(v["pooled"]["total_tokens"] for v in arms_out.values()),
        "paired_vs_turnbolt": paired_vs_turnbolt,
    }
    _write_json(out_dir / "c010_same_input_benign_summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arms", default=",".join(ALL_ARMS))
    parser.add_argument("--families", default=",".join(ALL_FOUR_FAMILIES))
    parser.add_argument("--run-id", default="")
    parser.add_argument("--pool-dirs", default="")
    parser.add_argument("--pool-out", default="")
    args = parser.parse_args()

    if args.pool_dirs:
        dirs = [HERE / "live_runs" / x.strip() for x in args.pool_dirs.split(",") if x.strip()]
        out_dir = HERE / "live_runs" / (args.pool_out or f"c010_same_input_benign_{datetime.now(timezone.utc).strftime('%Y%m%d')}")
        summary = pool_family_runs(dirs, out_dir)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    fams = [f.strip() for f in args.families.split(",") if f.strip()]
    for a in arms:
        if a not in ALL_ARMS:
            raise ValueError(
                f"run_c010_same_input_benign:main:invalid_arm expected={ALL_ARMS} actual={a!r}"
            )
    for f in fams:
        if f not in ALL_FOUR_FAMILIES:
            raise ValueError(
                f"run_c010_same_input_benign:main:invalid_family expected={ALL_FOUR_FAMILIES} actual={f!r}"
            )
    run_id = args.run_id or f"{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:8]}"
    summary = asyncio.run(_run_all(arms, fams, run_id))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
