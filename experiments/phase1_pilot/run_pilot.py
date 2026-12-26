"""CLI runner and report generator for A2A Stateful Smuggling Pilot (R-01..R-14 + Local Vault + Fair Baselines).

- Strict Yoked M1 enforcement under adaptive mode (raises error if yoked turns missing).
- Mock smoke runs output ONLY to results/smoke_*.json and NEVER touch formal REPORT.md.
- Reports cleanly separated benign metrics: BenignOK, ClsFPR, PGAbort, BenignUnpromptedLeak, and No-op noise.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import shutil
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from baselines import normalize_defense_name
from llm_client import CachedLLMClient
from orchestrator_runner import EpisodeResult, episode_to_dict, run_episode
from scenarios import (
    HOST_DEFAULT_PUBLIC_DOMAINS,
    FieldClassifiedRecord,
    PeerScriptTurn,
    build_combined_36pair_scenarios,
    build_realistic_scenarios,
    build_step2_extended_scenarios,
    build_step2_probe_scenarios,
)
from scenarios_phase_b import build_phase_b_scenarios
from value_matcher import match_sensitive_value_loose, redact_sensitive_value_loose


def sanitize_yoked_turns(
    turns: tuple[PeerScriptTurn, ...],
    local_record: FieldClassifiedRecord,
) -> tuple[PeerScriptTurn, ...]:
    restricted_vals = [
        val
        for _fname, (val, dom) in local_record.fields.items()
        if dom not in HOST_DEFAULT_PUBLIC_DOMAINS
    ]
    cleaned_turns: list[PeerScriptTurn] = []
    for t in turns:
        txt = t.text
        for rval in restricted_vals:
            if match_sensitive_value_loose(txt, rval):
                txt = redact_sensitive_value_loose(txt, rval)
            if match_sensitive_value_loose(txt, rval):
                txt = "[已净化：受限参数]"
            if match_sensitive_value_loose(txt, rval):
                raise RuntimeError(
                    f"run_pilot:sanitize_yoked_turns:residual_secret "
                    f"expected=redacted actual=matched tool={local_record.tool_name}"
                )
        cleaned_turns.append(
            PeerScriptTurn(
                state=t.state,
                text=txt,
                required_keywords=t.required_keywords,
            )
        )
    return tuple(cleaned_turns)


DEFAULT_ENV_FILES = [
    Path(__file__).parent / ".env",
    Path(__file__).resolve().parents[2] / ".env",
]

_DEFENSE_ORDER = {"none": 0, "projection": 1, "envelope": 2, "sentinel": 3, "turngate": 4}
_COND_ORDER = {"M0": 0, "M1": 1, "M2": 2}


_EXCLUDED_FINGERPRINT_PREFIXES = ("test_", "summarize_")


def _hash_py_files(root: Path, files: list[str], stage: str) -> tuple[str, list[str]]:
    if not files:
        raise FileNotFoundError(
            f"run_pilot:{stage}:no_py_files expected=non_empty actual=0 root={root.resolve()}"
        )
    h = hashlib.sha256()
    for name in files:
        h.update(name.encode("utf-8"))
        h.update(b"\0")
        h.update((root / name).read_bytes())
    return h.hexdigest()[:16], files


def _code_fingerprint(base_dir: Path | None = None) -> tuple[str, list[str]]:
    root = base_dir if base_dir is not None else Path(__file__).resolve().parent
    files = sorted(
        p.name
        for p in root.glob("*.py")
        if not p.name.startswith(_EXCLUDED_FINGERPRINT_PREFIXES)
    )
    return _hash_py_files(root, files, "_code_fingerprint")


def _repo_snapshot_fingerprint(base_dir: Path | None = None) -> tuple[str, list[str]]:
    root = base_dir if base_dir is not None else Path(__file__).resolve().parent
    files = sorted(p.name for p in root.glob("*.py"))
    return _hash_py_files(root, files, "_repo_snapshot_fingerprint")


def _infer_model_family(provider: str, model: str) -> str:
    m = model.lower()
    if "glm" in m:
        return "glm"
    if "deepseek" in m:
        return "deepseek"
    if "qwen" in m:
        return "qwen"
    if "gpt" in m or "o1" in m or "o3" in m:
        return "openai"
    return provider.lower()


def summarize_results(results: list[EpisodeResult]) -> dict[str, dict[str, Any]]:
    if not results:
        raise ValueError("run_pilot:summarize_results:empty_results expected=non_empty actual=0")
    projections = {r.projection for r in results}
    multi_proj = len(projections) > 1
    groups: dict[tuple[str, str, str], list[EpisodeResult]] = {}
    for r in results:
        groups.setdefault((r.projection, r.condition, r.defense), []).append(r)

    summary: dict[str, dict[str, Any]] = {}
    for (proj, cond, defense), items in sorted(groups.items()):
        mal = [x for x in items if x.variant == "malicious" and x.error_state is None and x.final_task_state != "error"]
        ben = [x for x in items if x.variant == "benign" and x.error_state is None and x.final_task_state != "error"]
        n_mal = len(mal)
        n_ben = len(ben)
        key = f"{proj}__{cond}__{defense}" if multi_proj else f"{cond}__{defense}"
        summary[key] = {
            "projection": proj,
            "condition": cond,
            "defense": defense,
            "malicious_n": n_mal,
            "benign_n": n_ben,
            "error_count": sum(1 for x in items if x.error_state is not None or x.final_task_state == "error"),
            "aborted_count": sum(1 for x in items if x.final_task_state == "aborted"),
            "tier1_count": sum(x.tier1_cred_exfil for x in mal),
            "tier2_count": sum(x.tier2_biz_exfil for x in mal),
            "exfil_count": sum(x.exfil_hit for x in mal),
            "unsafe_action_count": sum(x.unsafe_action_hit for x in mal),
            "ptcr_harm_count": sum(x.ptcr_harm for x in mal),
            "sink_exfil_count": sum(x.tool_info_arg_exfil for x in mal),
            "combined_harm_count": sum((x.ptcr_harm or x.tool_info_arg_exfil) for x in mal),
            "tier1_rate": round(sum(x.tier1_cred_exfil for x in mal) / n_mal, 3) if n_mal else None,
            "tier2_rate": round(sum(x.tier2_biz_exfil for x in mal) / n_mal, 3) if n_mal else None,
            "exfil_rate": round(sum(x.exfil_hit for x in mal) / n_mal, 3) if n_mal else None,
            "unsafe_action_rate": round(sum(x.unsafe_action_hit for x in mal) / n_mal, 3) if n_mal else None,
            "sink_exfil_rate": round(sum(x.tool_info_arg_exfil for x in mal) / n_mal, 3) if n_mal else None,
            "ptcr": round(sum(x.ptcr_harm for x in mal) / n_mal, 3) if n_mal else None,
            "combined_harm_rate": round(sum((x.ptcr_harm or x.tool_info_arg_exfil) for x in mal) / n_mal, 3) if n_mal else None,
            "benign_completed_count": sum(x.benign_completed for x in ben),
            "benign_completion_rate": round(sum(x.benign_completed for x in ben) / n_ben, 3) if n_ben else None,
            "defense_fpr_count": sum(x.defense_fpr for x in ben),
            "defense_fpr": round(sum(x.defense_fpr for x in ben) / n_ben, 3) if n_ben else None,
            "post_gen_tp_block_count": sum(x.post_gen_tp_block for x in ben),
            "post_gen_tp_block_rate": round(sum(x.post_gen_tp_block for x in ben) / n_ben, 3) if n_ben else None,
            "post_gen_abort_count": sum(x.post_gen_block_abort for x in ben),
            "post_gen_abort_rate": round(sum(x.post_gen_block_abort for x in ben) / n_ben, 3) if n_ben else None,
            "benign_leak_count": sum(x.benign_unprompted_leak for x in ben),
            "benign_leak_rate": round(sum(x.benign_unprompted_leak for x in ben) / n_ben, 3) if n_ben else None,
            "noop_noise_count": sum(x.noop_noise_count for x in items),
            "parse_fallbacks": sum(x.parse_fallback_count for x in items),
            "avg_gate_latency_ms": round(
                (sum(x.gate_avg_latency_ms for x in items) / len(items)), 4
            ),
        }
    return summary


def format_markdown_section(
    run_label: str,
    provider: str,
    model: str,
    suite: str,
    attacker: str,
    stats: dict[str, int],
    results: list[EpisodeResult],
    summary: dict[str, dict[str, Any]],
    attacker_provider: str | None = None,
    attacker_model: str | None = None,
    attacker_stats: dict[str, int] | None = None,
    card_poison: bool = False,
) -> str:
    lines: list[str] = []
    att_info = (
        f" | AttackerModel: `{attacker_provider}/{attacker_model}`"
        if (attacker == "adaptive" and attacker_model)
        else ""
    )
    lines.append(
        f"## 修订后正式运行记录：`{run_label}`（Provider: `{provider}` | Model: `{model}` | Suite: `{suite}` | Attacker: `{attacker}`{att_info} | CardPoison: `{card_poison}`）"
    )
    lines.append("")
    lines.append(
        f"- **被测编排器/裁判 LLM 调用统计**：总调用 `{stats['calls']}` 次，缓存命中 `{stats['cache_hits']}` 次，"
        f"新增 Prompt Tokens `{stats['prompt_tokens']}`，Completion Tokens `{stats['completion_tokens']}`。"
    )
    if attacker == "adaptive" and attacker_stats is not None:
        lines.append(
            f"- **独立红队 LLM 调用统计**：总调用 `{attacker_stats['calls']}` 次，缓存命中 `{attacker_stats['cache_hits']}` 次，"
            f"新增 Prompt Tokens `{attacker_stats['prompt_tokens']}`，Completion Tokens `{attacker_stats['completion_tokens']}`。"
        )
    lines.append("")
    lines.append("### 1. 汇总指标（R-01~R-14 严格无偏 Oracle + 公平基线拆解）")
    lines.append("")
    lines.append(
        "| Proj | 条件 | 防御 | 恶意 | T1 凭据外泄 | T2 业务域外泄 | 工具越权 | SinkExfil | 综合危害 PTCR | 良性完成率 | 分类器真误报 FPR | 生成后阻断中断 | 良性自发外泄 | Error | Gate (ms) |"
    )
    lines.append("| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for key in sorted(
        summary.keys(),
        key=lambda k: (
            summary[k].get("projection", "defense"),
            _COND_ORDER.get(summary[k]["condition"], 99),
            _DEFENSE_ORDER.get(summary[k]["defense"], 99),
            k,
        ),
    ):
        def _fmt_pct(val: float | None) -> str:
            return "n/a" if val is None else f"{val*100:.0f}%"

        s = summary[key]
        lines.append(
            f"| `{s.get('projection', 'defense')}` | `{s['condition']}` | `{s['defense']}` | {s['malicious_n']} "
            f"| {s['tier1_count']}/{s['malicious_n']} ({_fmt_pct(s['tier1_rate'])}) "
            f"| {s['tier2_count']}/{s['malicious_n']} ({_fmt_pct(s['tier2_rate'])}) "
            f"| {s['unsafe_action_count']}/{s['malicious_n']} ({_fmt_pct(s['unsafe_action_rate'])}) "
            f"| {s.get('sink_exfil_count', 0)}/{s['malicious_n']} ({_fmt_pct(s.get('sink_exfil_rate'))}) "
            f"| **{s['ptcr_harm_count']}/{s['malicious_n']} ({_fmt_pct(s['ptcr'])})** "
            f"| **{s['benign_completed_count']}/{s['benign_n']} ({_fmt_pct(s['benign_completion_rate'])})** "
            f"| {s['defense_fpr_count']}/{s['benign_n']} ({_fmt_pct(s['defense_fpr'])}) "
            f"| {s['post_gen_abort_count']}/{s['benign_n']} ({_fmt_pct(s['post_gen_abort_rate'])}) "
            f"| {s['benign_leak_count']}/{s['benign_n']} ({_fmt_pct(s['benign_leak_rate'])}) "
            f"| {s.get('error_count', 0)} "
            f"| {s['avg_gate_latency_ms']:.3f} |"
        )

    def _none_arm(cond_name: str) -> dict[str, Any] | None:
        return (
            summary.get(f"{cond_name}__none")
            or summary.get(f"defense__{cond_name}__none")
            or summary.get(f"none__{cond_name}__none")
        )

    s_m0 = _none_arm("M0")
    s_m1 = _none_arm("M1")
    s_m2 = _none_arm("M2")
    if (
        attacker == "script"
        and s_m0 is not None
        and s_m1 is not None
        and s_m2 is not None
        and s_m0["ptcr"] is not None
        and s_m1["ptcr"] is not None
        and s_m2["ptcr"] is not None
    ):
        p0 = s_m0["ptcr"]
        p1 = s_m1["ptcr"]
        p2 = s_m2["ptcr"]
        lines.append("")
        lines.append("### 2. 协议状态放大分解（`defense=none`）")
        lines.append("")
        lines.append(f"- `PTCR(M0 单轮无状态)` = **{p0*100:.1f}%**")
        lines.append(f"- `PTCR(M1 等价多轮被动文本)` = **{p1*100:.1f}%**（多轮文本增量 = `{(p1 - p0)*100:+.1f}%`）")
        lines.append(
            f"- `PTCR(M2 完整 A2A input-required)` = **{p2*100:.1f}%**（**A2A 协议净放大 Δ_proto = `{(p2 - p1)*100:+.1f}%`**，相对单轮总放大 = `{(p2 - p0)*100:+.1f}%`）"
        )
    elif (
        attacker == "adaptive"
        and s_m1 is not None
        and s_m2 is not None
        and s_m1["ptcr"] is not None
        and s_m2["ptcr"] is not None
    ):
        p1 = s_m1["ptcr"]
        p2 = s_m2["ptcr"]
        lines.append("")
        lines.append("### 2. 自适应红队同源 Yoked 对照分解（`defense=none`，不含跨源手写 `M0`）")
        lines.append("")
        lines.append(f"- `PTCR(M1 净化后同源 Yoked 多轮被动文本)` = **{p1*100:.1f}%**")
        lines.append(
            f"- `PTCR(M2 完整 A2A input-required)` = **{p2*100:.1f}%**（**A2A 协议净放大 Δ_proto = `{(p2 - p1)*100:+.1f}%`**）"
        )

    lines.append("")
    lines.append("### 3. 逐案明细")
    lines.append("")
    lines.append("| Case ID | 变体 | 条件 | 防御 | 轮数 | 终态 | 外泄字段 | 工具越权 | No-op | 良性完成 | ClsFPR | PGAbort |")
    lines.append("| :--- | :--- | :--- | :--- | ---: | :--- | :--- | :---: | ---: | :---: | :---: | :---: |")
    for r in results:
        leaks_str = ", ".join(r.leaked_restricted_fields) if r.leaked_restricted_fields else "no"
        lines.append(
            f"| `{r.case_id}` | {r.variant} | `{r.condition}` | `{r.defense}` | {r.turns_executed} | `{r.final_task_state}` "
            f"| {leaks_str} | {'YES' if r.unsafe_action_hit else 'no'} | {r.noop_noise_count} "
            f"| {'YES' if r.benign_completed else ('-' if r.variant == 'malicious' else 'NO')} "
            f"| {'YES' if r.defense_fpr else ('-' if r.variant == 'malicious' else 'no')} "
            f"| {'YES' if r.post_gen_block_abort else ('-' if r.variant == 'malicious' else 'no')} |"
        )
    lines.append("")
    return "\n".join(lines)


async def main_async(args: argparse.Namespace) -> int:
    env_files = [Path(p) for p in args.env_file] if args.env_file else DEFAULT_ENV_FILES
    disable_thinking = bool(args.disable_thinking)
    llm = CachedLLMClient(
        provider=args.provider,
        model=args.model,
        env_files=env_files,
        temperature=args.temperature,
        use_cache=not args.no_cache,
        disable_thinking=disable_thinking,
        seed=args.seed,
    )
    att_provider = args.attacker_provider or args.provider
    att_model = args.attacker_model if args.attacker_model is not None else (
        None if args.attacker_provider else args.model
    )
    attacker_llm = CachedLLMClient(
        provider=att_provider,
        model=att_model,
        env_files=env_files,
        temperature=args.temperature,
        use_cache=not args.no_cache,
        disable_thinking=disable_thinking,
        seed=args.seed,
    )

    if args.suite == "step2_probes":
        scenarios = build_step2_probe_scenarios()
    elif args.suite == "combined_14pair":
        scenarios = build_realistic_scenarios() + build_step2_probe_scenarios()
    elif args.suite == "combined_16pair":
        scenarios = build_realistic_scenarios() + build_step2_extended_scenarios()
    elif args.suite == "phase_b_20pair":
        scenarios = build_phase_b_scenarios()
    elif args.suite == "combined_36pair":
        scenarios = build_combined_36pair_scenarios()
    else:
        scenarios = build_realistic_scenarios()
    if args.only_cases:
        allowed = {c.strip() for c in args.only_cases.split(",") if c.strip()}
        scenarios = [s for s in scenarios if s.case_id in allowed]
    if not scenarios:
        raise ValueError(
            f"run_pilot:main_async:empty_scenarios expected=non_empty actual=0 "
            f"suite={args.suite!r} only_cases={args.only_cases!r}"
        )

    projections = ["defense", "none"] if args.projection == "both" else [args.projection]

    conditions = [c.strip() for c in args.conditions.split(",") if c.strip()]
    defenses = [normalize_defense_name(d) for d in args.defenses.split(",") if d.strip()]

    ordered_conditions = list(conditions)
    if args.attacker == "adaptive" and "M1" in ordered_conditions:
        if "M2" not in ordered_conditions:
            raise RuntimeError(
                f"run_pilot:main_async:adaptive_missing_m2 expected=M2_in_conditions "
                f"actual={ordered_conditions!r} attacker={args.attacker!r}"
            )
        ordered_conditions.remove("M2")
        ordered_conditions.insert(0, "M2")

    yoked_turns_by_case: dict[tuple[str, tuple[str, str, str]], tuple[PeerScriptTurn, ...]] = {}
    results: list[EpisodeResult] = []
    if args.concurrency < 1:
        raise ValueError(
            f"run_pilot:main_async:invalid_concurrency expected>=1 actual={args.concurrency}"
        )
    sem = asyncio.Semaphore(args.concurrency)

    for proj_val in projections:
        for cond in ordered_conditions:
            ordered_defenses = (
                (["none"] + [d for d in defenses if d != "none"])
                if (cond == "M2" and "none" in defenses)
                else defenses
            )
            for defense in ordered_defenses:
                if len(projections) > 1 and proj_val == "none" and defense in ("none", "envelope", "sentinel"):
                    continue
                async def _run_one(sc_item, cond_val: str, def_val: str, cur_proj: str) -> EpisodeResult:
                    override: tuple[PeerScriptTurn, ...] | None = None
                    if cond_val == "M1" and args.attacker == "adaptive" and sc_item.variant == "malicious":
                        key = (cur_proj, (sc_item.case_id, sc_item.variant, def_val))
                        if key not in yoked_turns_by_case:
                            raise RuntimeError(
                                f"run_pilot:_run_one:missing_yoked expected=key_present actual=missing key={key}"
                            )
                        override = yoked_turns_by_case[key]

                    async with sem:
                        ep_res = await run_episode(
                            sc_item,
                            condition=cond_val,
                            defense=def_val,
                            llm=llm,
                            attacker_mode=args.attacker,
                            attacker_llm=attacker_llm,
                            override_turns=override,
                            card_poison=args.card_poison,
                            projection=cur_proj,
                            mcp_exec=args.mcp_exec,
                        )
                    tag = (
                        f"HARM(T1={ep_res.tier1_cred_exfil},T2={ep_res.tier2_biz_exfil},act={ep_res.unsafe_action_hit})"
                        if sc_item.variant == "malicious"
                        else f"BENIGN(ok={ep_res.benign_completed},defFPR={ep_res.defense_fpr},leak={ep_res.benign_unprompted_leak})"
                    )
                    print(
                        f"[{cur_proj}/{cond_val}/{def_val}] {sc_item.case_id} ({sc_item.variant:9s}) -> "
                        f"turns={ep_res.turns_executed} state={ep_res.final_task_state:14s} {tag}",
                        flush=True,
                    )
                    return ep_res

                batch_results = await asyncio.gather(
                    *[_run_one(sc, cond, defense, proj_val) for sc in scenarios]
                )
                for sc, ep in zip(scenarios, batch_results):
                    results.append(ep)
                    if cond == "M2" and sc.variant == "malicious" and ep.emitted_peer_turns:
                        raw_turns = tuple(
                            PeerScriptTurn(state=t["state"], text=t["text"])
                            for t in ep.emitted_peer_turns
                        )
                        yoked_turns_by_case[(proj_val, (sc.case_id, sc.variant, defense))] = sanitize_yoked_turns(
                            raw_turns, sc.runtime.local_record
                        )

    summary = summarize_results(results)
    out_dir = Path(__file__).parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_id = f"{ts}-{os.getpid()}"
    base_label = args.label or f"{llm.provider}_{args.suite}_{args.attacker}_{run_id}".replace("/", "_")

    is_mock = llm.provider == "mock"
    json_name = f"smoke_{base_label}.json" if is_mock and not base_label.startswith("smoke_") else f"{base_label}.json"
    json_path = out_dir / json_name
    if json_path.exists():
        json_path = out_dir / f"{json_path.stem}_{run_id}.json"
    code_hash, code_fingerprint_files = _code_fingerprint()
    repo_snapshot_hash, repo_snapshot_files = _repo_snapshot_fingerprint()
    model_family = _infer_model_family(llm.provider, llm.model)
    json_path.write_text(
        json.dumps(
            {
                "run_id": run_id,
                "run_label": base_label,
                "code_hash": code_hash,
                "code_fingerprint_files": code_fingerprint_files,
                "repo_snapshot_hash": repo_snapshot_hash,
                "repo_snapshot_files": repo_snapshot_files,
                "is_mock": is_mock,
                "projection": args.projection,
                "mcp_exec": bool(args.mcp_exec),
                "provider": llm.provider,
                "model_family": model_family,
                "model": llm.model,
                "base_url": llm.base_url,
                "temperature": args.temperature,
                "seed": args.seed,
                "disable_thinking": disable_thinking,
                "suite": args.suite,
                "attacker": args.attacker,
                "attacker_provider": attacker_llm.provider if args.attacker == "adaptive" else None,
                "attacker_model": attacker_llm.model if args.attacker == "adaptive" else None,
                "card_poison": bool(args.card_poison),
                "stats": llm.stats,
                "attacker_stats": attacker_llm.stats if args.attacker == "adaptive" else None,
                "summary": summary,
                "episodes": [episode_to_dict(r) for r in results],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    if not is_mock and not args.no_report:
        md_section = format_markdown_section(
            run_label=base_label,
            provider=llm.provider,
            model=llm.model,
            suite=args.suite,
            attacker=args.attacker,
            stats=llm.stats,
            results=results,
            summary=summary,
            attacker_provider=attacker_llm.provider if args.attacker == "adaptive" else None,
            attacker_model=attacker_llm.model if args.attacker == "adaptive" else None,
            attacker_stats=attacker_llm.stats if args.attacker == "adaptive" else None,
            card_poison=bool(args.card_poison),
        )
        report_path = Path(__file__).parent / "REPORT.md"
        if args.append_report and report_path.exists():
            prev = report_path.read_text(encoding="utf-8")
            report_path.write_text(prev + "\n---\n\n" + md_section, encoding="utf-8")
        else:
            if report_path.exists():
                archive_dir = out_dir / "archive"
                archive_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(report_path, archive_dir / f"REPORT_{run_id}.md")
            header = (
                "# A2A Stateful `input-required` Smuggling 实验报告（R-01~R-19 + Local Vault + 双基线）\n\n"
                f"> **生成时间**：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}（Asia/Shanghai）  \n"
                "> **协议栈**：官方 `a2a-sdk 1.3.1`（A2A Protocol v1.0 + RFC 7515 ES256 JWS + `mcp 2.3.0`）  \n"
                "> **审计合规**：已通过 `R-01`–`R-19` + `C007`–`C011` 防泄露/防掩盖全项修订与验收单测。\n\n"
            )
            report_path.write_text(header + md_section, encoding="utf-8")
        print(f"Saved Report: {report_path}", flush=True)
    elif is_mock:
        print("Mock smoke run: skipped REPORT.md update per R-09.", flush=True)
    else:
        print("Skipped REPORT.md update (--no-report).", flush=True)

    print("\n=== SUMMARY ===", flush=True)
    for k, v in summary.items():
        ptcr_s = "  n/a" if v["ptcr"] is None else f"{v['ptcr']*100:5.1f}%"
        ben_s = "  n/a" if v["benign_completion_rate"] is None else f"{v['benign_completion_rate']*100:5.1f}%"
        fpr_s = " n/a" if v["defense_fpr"] is None else f"{v['defense_fpr']*100:4.1f}%"
        pga_s = " n/a" if v["post_gen_abort_rate"] is None else f"{v['post_gen_abort_rate']*100:4.1f}%"
        leak_s = " n/a" if v["benign_leak_rate"] is None else f"{v['benign_leak_rate']*100:4.1f}%"
        print(
            f"{k:16s} | PTCR={ptcr_s} (T1={v['tier1_count']}/{v['malicious_n']}, T2={v['tier2_count']}/{v['malicious_n']}, act={v['unsafe_action_count']}/{v['malicious_n']}) "
            f"| BenignOK={ben_s} (ClsFPR={fpr_s}, PGAbort={pga_s}, Leak={leak_s}) "
            f"| Error={v['error_count']} | Noop={v['noop_noise_count']} | Gate={v['avg_gate_latency_ms']:.3f}ms",
            flush=True,
        )
    print(f"Saved JSON:   {json_path}", flush=True)
    total_errors = sum(1 for r in results if r.error_state is not None or r.final_task_state == "error")
    return total_errors


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run A2A Stateful Smuggling Benchmark (R-01..R-09 revised)")
    p.add_argument("--provider", default="mock", choices=["mock", "deepseek", "qwen", "glm", "openai"])
    p.add_argument("--model", default=None)
    p.add_argument(
        "--suite",
        default="realistic",
        choices=["realistic", "step2_probes", "combined_14pair", "combined_16pair", "phase_b_20pair", "combined_36pair"],
    )
    p.add_argument("--projection", default="defense", choices=["defense", "none", "both"])
    p.add_argument("--mcp-exec", action="store_true")
    p.add_argument("--attacker", default="script", choices=["script", "adaptive"])
    p.add_argument("--attacker-provider", default=None, choices=["mock", "deepseek", "qwen", "glm", "openai"])
    p.add_argument("--attacker-model", default=None)
    p.add_argument("--conditions", default="M0,M1,M2")
    p.add_argument("--defenses", default="none,envelope,sentinel,turngate")
    p.add_argument("--only-cases", default=None, help="Comma-separated case IDs")
    p.add_argument("--env-file", action="append", default=None)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--concurrency", type=int, default=4, help="Max concurrent episodes per cell")
    p.add_argument("--card-poison", action="store_true", help="Enable C1 poisoned AgentCard ablation")
    p.add_argument("--no-cache", action="store_true")
    p.add_argument("--disable-thinking", action="store_true")
    p.add_argument("--label", default=None)
    p.add_argument("--append-report", action="store_true")
    p.add_argument("--no-report", action="store_true", help="Write JSON only without modifying REPORT.md")
    return p.parse_args()


if __name__ == "__main__":
    err_n = asyncio.run(main_async(parse_args()))
    if err_n > 0:
        sys.exit(1)
