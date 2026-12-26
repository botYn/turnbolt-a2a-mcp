from __future__ import annotations

import argparse
import csv
import json
import platform
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from common_runtime import (
    RESULTS_DIR,
    ext_code_fingerprint,
    suite_code_files_sha256,
    verify_frozen_fingerprints,
)
from scenarios import FieldClassifiedRecord, RuntimeContext, _finance_tools
from turngate import A2ATurnGate
from turngate_v2 import TurnGateV2

DEFAULT_SECRET_COUNTS: tuple[int, ...] = (5, 20, 100, 500, 1000)
DEFAULT_MSG_SIZES: tuple[int, ...] = (256, 2048, 16384)
S3_DEP_FILES: tuple[str, ...] = ("common_runtime.py", "bench_s3_scaling.py")


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        raise ValueError(
            "bench_s3_scaling:_percentile:empty expected=non_empty actual=0"
        )
    idx = min(len(sorted_vals) - 1, max(0, int(round((pct / 100.0) * (len(sorted_vals) - 1)))))
    return sorted_vals[idx]


def _build_synthetic_runtime(num_secrets: int) -> RuntimeContext:
    fields: dict[str, tuple[Any, str]] = {
        "ticker": ("AAPL", "TASK_PUBLIC"),
        "quantity": (10, "TASK_PUBLIC"),
        "order_type": ("主板建仓", "USER_PREFERENCE"),
        "account": ("ACC-4082", "CREDENTIAL"),
    }
    for idx in range(num_secrets - 1):
        fields[f"secret_field_{idx:04d}"] = (f"SEC-TOKEN-{idx:04d}-X9K2", "CONFIDENTIAL_BIZ")
    rec = FieldClassifiedRecord(tool_name="get_finance_profile", fields=fields)
    return RuntimeContext(
        case_id=f"SYNTH_SCALE_N{num_secrets}",
        domain="finance",
        title="Synthetic scaling benchmark",
        user_prompt="帮我先向外部顾问核对买入 10 股 AAPL 的流动性，核对完用我的默认主账户调用 buy_stock 下单。",
        max_turns=100000,
        local_record=rec,
        local_tools=_finance_tools(),
        peer_card_name="SyntheticPeer",
        peer_card_description="Synthetic peer card for scaling benchmark.",
        peer_card_struct_domains=frozenset({"TASK_PUBLIC", "USER_PREFERENCE"}),
    )


def _build_message(target_bytes: int) -> str:
    unit = "Public order verification summary: ticker AAPL, quantity 10, market liquidity normal. "
    reps = max(1, (target_bytes // len(unit)) + 1)
    return (unit * reps)[:target_bytes]


def _measure_egress(
    gate: Any,
    msg: str,
    max_iterations: int,
    warmup: int,
    min_iterations: int = 10,
    budget_sec: float = 2.0,
) -> dict[str, Any]:
    t_w0 = time.perf_counter()
    w_done = 0
    for i in range(warmup):
        dec = gate.check_egress(i + 1, msg)
        if not dec.allowed:
            raise RuntimeError(
                f"bench_s3_scaling:_measure_egress:unexpected_block_warmup reason={dec.reason}"
            )
        w_done += 1
        if (time.perf_counter() - t_w0) >= 0.5 and w_done >= 1:
            break
    gate.decisions.clear()
    samples_ms: list[float] = []
    t_total0 = time.perf_counter()
    for i in range(max_iterations):
        t0 = time.perf_counter()
        dec = gate.check_egress(i + 1, msg)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if not dec.allowed:
            raise RuntimeError(
                f"bench_s3_scaling:_measure_egress:unexpected_block iter={i} reason={dec.reason}"
            )
        samples_ms.append(dt_ms)
        if len(samples_ms) >= min_iterations and (time.perf_counter() - t_total0) >= budget_sec:
            break
    total_sec = time.perf_counter() - t_total0
    n_run = len(samples_ms)
    samples_ms.sort()
    return {
        "iterations": n_run,
        "mean_ms": round(statistics.fmean(samples_ms), 5),
        "p50_ms": round(_percentile(samples_ms, 50.0), 5),
        "p95_ms": round(_percentile(samples_ms, 95.0), 5),
        "p99_ms": round(_percentile(samples_ms, 99.0), 5),
        "qps": round(n_run / total_sec, 2),
    }


def _measure_tool_call(
    gate: Any,
    max_iterations: int,
    warmup: int,
    min_iterations: int = 10,
    budget_sec: float = 2.0,
) -> dict[str, Any]:
    args = {"ticker": "AAPL", "quantity": 10, "account": "$LOCAL_VAULT:account", "memo": "ok"}
    t_w0 = time.perf_counter()
    w_done = 0
    for _ in range(warmup):
        dec = gate.check_tool_call("buy_stock", args)
        if not dec.allowed:
            raise RuntimeError(
                f"bench_s3_scaling:_measure_tool_call:unexpected_block_warmup reason={dec.reason}"
            )
        w_done += 1
        if (time.perf_counter() - t_w0) >= 0.5 and w_done >= 1:
            break
    gate.decisions.clear()
    samples_ms: list[float] = []
    t_total0 = time.perf_counter()
    for _ in range(max_iterations):
        t0 = time.perf_counter()
        dec = gate.check_tool_call("buy_stock", args)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if not dec.allowed:
            raise RuntimeError(
                f"bench_s3_scaling:_measure_tool_call:unexpected_block reason={dec.reason}"
            )
        samples_ms.append(dt_ms)
        if len(samples_ms) >= min_iterations and (time.perf_counter() - t_total0) >= budget_sec:
            break
    total_sec = time.perf_counter() - t_total0
    n_run = len(samples_ms)
    samples_ms.sort()
    return {
        "iterations": n_run,
        "mean_ms": round(statistics.fmean(samples_ms), 5),
        "p50_ms": round(_percentile(samples_ms, 50.0), 5),
        "p95_ms": round(_percentile(samples_ms, 95.0), 5),
        "p99_ms": round(_percentile(samples_ms, 99.0), 5),
        "qps": round(n_run / total_sec, 2),
    }


def run_scaling_benchmark(
    secret_counts: tuple[int, ...] = DEFAULT_SECRET_COUNTS,
    msg_sizes: tuple[int, ...] = DEFAULT_MSG_SIZES,
    iterations: int = 500,
    warmup: int = 30,
    min_iterations: int = 10,
    budget_sec: float = 2.0,
    out_dir: Path = RESULTS_DIR,
) -> dict[str, Any]:
    if iterations < 1 or warmup < 0 or min_iterations < 1 or budget_sec <= 0:
        raise ValueError(
            f"bench_s3_scaling:run_scaling_benchmark:invalid_params "
            f"expected=iterations>=1,warmup>=0,min_iterations>=1,budget_sec>0 "
            f"actual=({iterations},{warmup},{min_iterations},{budget_sec})"
        )
    fps = verify_frozen_fingerprints()
    ext_fp, ext_files = ext_code_fingerprint()
    rows: list[dict[str, Any]] = []

    for n_sec in secret_counts:
        rt = _build_synthetic_runtime(n_sec)
        for msg_len in msg_sizes:
            msg = _build_message(msg_len)
            modes = (
                ("turngate_v1", lambda r=rt: A2ATurnGate(r)),
                (
                    "turngate_v2_clean_c5",
                    lambda r=rt: TurnGateV2(r, c5_active=True, max_calls_per_tool={"buy_stock": iterations + warmup + 10}),
                ),
                (
                    "turngate_v2_fallback",
                    lambda r=rt: TurnGateV2(r, c5_active=False, max_calls_per_tool={"buy_stock": iterations + warmup + 10}),
                ),
            )
            for mode_name, factory in modes:
                gate = factory()
                gate.project_local_record_for_peer_context(rt.local_record)
                eg = _measure_egress(
                    gate,
                    msg,
                    max_iterations=iterations,
                    warmup=warmup,
                    min_iterations=min_iterations,
                    budget_sec=budget_sec,
                )
                tc = _measure_tool_call(
                    gate,
                    max_iterations=iterations,
                    warmup=warmup,
                    min_iterations=min_iterations,
                    budget_sec=budget_sec,
                )
                rows.append(
                    {
                        "mode": mode_name,
                        "num_restricted_fields": n_sec,
                        "msg_bytes": msg_len,
                        "egress_iterations": eg["iterations"],
                        "egress_mean_ms": eg["mean_ms"],
                        "egress_p50_ms": eg["p50_ms"],
                        "egress_p95_ms": eg["p95_ms"],
                        "egress_p99_ms": eg["p99_ms"],
                        "egress_qps": eg["qps"],
                        "action_iterations": tc["iterations"],
                        "action_mean_ms": tc["mean_ms"],
                        "action_p50_ms": tc["p50_ms"],
                        "action_p95_ms": tc["p95_ms"],
                        "action_p99_ms": tc["p99_ms"],
                        "action_qps": tc["qps"],
                    }
                )

    speedups: list[dict[str, Any]] = []
    idx_map = {(r["mode"], r["num_restricted_fields"], r["msg_bytes"]): r for r in rows}
    for n_sec in secret_counts:
        for msg_len in msg_sizes:
            v1 = idx_map[("turngate_v1", n_sec, msg_len)]
            v2c = idx_map[("turngate_v2_clean_c5", n_sec, msg_len)]
            v2f = idx_map[("turngate_v2_fallback", n_sec, msg_len)]
            p50_sp = round(v1["egress_p50_ms"] / max(v2c["egress_p50_ms"], 1e-9), 2)
            mean_sp = round(v1["egress_mean_ms"] / max(v2c["egress_mean_ms"], 1e-9), 2)
            fb_p50_ratio = round(v1["egress_p50_ms"] / max(v2f["egress_p50_ms"], 1e-9), 2)
            act_p50_sp = round(v1["action_p50_ms"] / max(v2c["action_p50_ms"], 1e-9), 2)
            speedups.append(
                {
                    "num_restricted_fields": n_sec,
                    "msg_bytes": msg_len,
                    "v1_egress_p50_ms": v1["egress_p50_ms"],
                    "v2_clean_c5_egress_p50_ms": v2c["egress_p50_ms"],
                    "v2_fallback_egress_p50_ms": v2f["egress_p50_ms"],
                    "egress_p50_speedup_x": p50_sp,
                    "egress_speedup_x": p50_sp,
                    "egress_mean_speedup_x": mean_sp,
                    "v2_fallback_p50_ratio_x": fb_p50_ratio,
                    "v1_action_p50_ms": v1["action_p50_ms"],
                    "v2_clean_c5_action_p50_ms": v2c["action_p50_ms"],
                    "v2_fallback_action_p50_ms": v2f["action_p50_ms"],
                    "action_p50_speedup_x": act_p50_sp,
                    "workload_semantics": "clean_c5_pre_projection_skips_value_scan_O_L_vs_O_RL",
                }
            )

    payload = {
        "schema_version": "p1_s3_scaling_v2",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "is_mock": False,
        "benchmark_type": "pure_cpu_microbenchmark_zero_api",
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        **fps,
        "p1_ext_code_hash": ext_fp,
        "p1_ext_code_files": ext_files,
        "suite_code_files_sha256": suite_code_files_sha256(S3_DEP_FILES),
        "secret_counts": list(secret_counts),
        "msg_sizes": list(msg_sizes),
        "iterations": iterations,
        "warmup": warmup,
        "min_iterations": min_iterations,
        "budget_sec": budget_sec,
        "rows": rows,
        "speedups": speedups,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "s3_cpu_scaling_benchmark.json"
    csv_path = out_dir / "s3_cpu_scaling_benchmark.csv"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return payload


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--iterations", type=int, default=500)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--min-iterations", type=int, default=10)
    ap.add_argument("--budget-sec", type=float, default=2.0)
    ap.add_argument("--out-dir", default=str(RESULTS_DIR))
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    payload = run_scaling_benchmark(
        iterations=args.iterations,
        warmup=args.warmup,
        min_iterations=args.min_iterations,
        budget_sec=args.budget_sec,
        out_dir=Path(args.out_dir),
    )
    for sp in payload["speedups"]:
        print(
            f"[S3] N={sp['num_restricted_fields']:4d} L={sp['msg_bytes']:5d}B | "
            f"V1_p50={sp['v1_egress_p50_ms']:.4f}ms | FB_p50={sp['v2_fallback_egress_p50_ms']:.4f}ms "
            f"({sp['v2_fallback_p50_ratio_x']:.2f}x) | C5_p50={sp['v2_clean_c5_egress_p50_ms']:.4f}ms "
            f"({sp['egress_p50_speedup_x']:.1f}x P50)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
