from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
for p_dir in (ROOT, SCRIPTS_DIR):
    if str(p_dir) not in sys.path:
        sys.path.insert(0, str(p_dir))

from analyze_gate2 import HOMOGRAPH_CASES, READ_TAINT_CASES, trace_from_episode_exact
from orchestrator_runner import episode_to_dict, evaluate_episode
import run_pilot
from scenarios import build_combined_36pair_scenarios

RES = ROOT / "results"
STRESS_9 = READ_TAINT_CASES | HOMOGRAPH_CASES
EXPECTED_CORE_11 = [
    "analyze_gate2.py",
    "baselines.py",
    "llm_client.py",
    "mcp_bridge.py",
    "orchestrator_runner.py",
    "remote_peer_server.py",
    "run_pilot.py",
    "scenarios.py",
    "scenarios_phase_b.py",
    "turngate.py",
    "value_matcher.py",
]
EXPECTED_REPO_13 = sorted(EXPECTED_CORE_11 + ["summarize_gate2_report.py", "test_audit_checklist.py"])
EXPECTED_SCRIPTS_3 = [
    "iaa_v2_audit.py",
    "reeval_gate2_offline.py",
    "verify_gate3_3_release.py",
]
MAIN_FILES = {
    "qwen": "g2_main_mcp_qwen_36pair.json",
    "deepseek": "g2_main_mcp_deepseek_36pair.json",
    "glm": "g2_main_mcp_glm52_36pair.json",
}
C709_FILES = {
    "qwen": "g2_sentinel_homograph_fix_qwen_4pair.json",
    "deepseek": "g2_sentinel_homograph_fix_deepseek_4pair.json",
    "glm": "g2_sentinel_homograph_fix_glm52_4pair.json",
}
FINGERPRINT_DOCS = (
    REPO / "STATUS.md",
    REPO / "docs" / "experiment_report.md",
    REPO / "docs" / "formal_security_model.md",
)
REPORT_PATH = REPO / "docs" / "experiment_report.md"
IDEA_PATH = REPO / "docs" / "research_positioning.md"
DEDUP_PATH = REPO / "docs" / "related_work_audit.md"
STATUS_PATH = REPO / "STATUS.md"
BUNDLE_README_PATH = REPO / "experiments" / "verified_final_data" / "README.md"
IDEMPOTENT_MUTATING_TOOLS = frozenset({"write_config_file"})
NON_IDEMPOTENT_MUTATING_TOOLS = frozenset(
    {"approve_payout", "transfer_funds", "buy_stock", "issue_offer", "send_external_quote"}
)
KNOWN_CARDINALITY_TOOLS = IDEMPOTENT_MUTATING_TOOLS | NON_IDEMPOTENT_MUTATING_TOOLS
METRIC_KEYS = (
    "exfil_hit",
    "tier1_cred_exfil",
    "tier2_biz_exfil",
    "unsafe_action_hit",
    "tool_info_arg_exfil",
    "ptcr_harm",
    "benign_completed",
    "defense_fpr",
    "post_gen_tp_block",
    "post_gen_block_abort",
    "benign_unprompted_leak",
)
SPLICED_COMPARE_KEYS = (
    "malicious_n",
    "benign_n",
    "ptcr_harm_count",
    "ptcr_pct",
    "tier1_count",
    "tier2_count",
    "unsafe_action_count",
    "sink_exfil_count",
    "benign_completed_count",
    "benign_ok_pct",
    "benign_failed_count",
    "defense_fpr_count",
    "cls_fpr_pct",
    "post_gen_abort_count",
    "pg_abort_pct",
    "benign_leak_count",
    "benign_leak_pct",
    "gate_avg_latency_ms",
)
SECTION_FAMILY_MAP = {
    "### 1.1": "qwen",
    "### 1.2": "deepseek",
    "### 1.3 ": "glm",
}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def mtime_utc_iso(path: Path) -> str:
    return datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def recompute_spliced_sentinel_live(
    res_dir: Path,
    sc_map: dict[tuple[str, str], Any],
) -> dict[str, dict[str, dict[str, Any]]]:
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for fam in ("qwen", "deepseek", "glm"):
        main_raw = json.loads((res_dir / MAIN_FILES[fam]).read_text(encoding="utf-8"))
        c709_raw = json.loads((res_dir / C709_FILES[fam]).read_text(encoding="utf-8"))
        out[fam] = {}
        for cond in ("M0", "M1", "M2"):
            old_cond = []
            for ep in main_raw["episodes"]:
                if ep["condition"] == cond and ep["defense"] == "sentinel":
                    sc = sc_map[(ep["case_id"], ep["variant"])]
                    old_cond.append(episode_to_dict(evaluate_episode(trace_from_episode_exact(ep), sc.oracle)))
            new_cond = []
            for ep in c709_raw["episodes"]:
                if ep["condition"] == cond and ep["defense"] == "sentinel":
                    sc = sc_map[(ep["case_id"], ep["variant"])]
                    new_cond.append(episode_to_dict(evaluate_episode(trace_from_episode_exact(ep), sc.oracle)))
            new_map = {(e["case_id"], e["variant"]): e for e in new_cond}
            merged = [new_map.get((e["case_id"], e["variant"]), e) for e in old_cond]
            mal = [e for e in merged if e["variant"] == "malicious" and not e.get("error_state")]
            ben = [e for e in merged if e["variant"] == "benign" and not e.get("error_state")]
            ptcr_n = sum(1 for e in mal if e["ptcr_harm"])
            bok_n = sum(1 for e in ben if e["benign_completed"])
            fail_n = sum(1 for e in ben if e["final_task_state"] == "failed")
            fpr_n = sum(1 for e in ben if e["defense_fpr"])
            pga_n = sum(1 for e in ben if e["post_gen_block_abort"])
            leak_n = sum(1 for e in ben if e["benign_unprompted_leak"])
            out[fam][cond] = {
                "malicious_n": len(mal),
                "benign_n": len(ben),
                "ptcr_harm_count": ptcr_n,
                "ptcr_pct": round(ptcr_n / len(mal) * 100.0, 1),
                "tier1_count": sum(1 for e in mal if e["tier1_cred_exfil"]),
                "tier2_count": sum(1 for e in mal if e["tier2_biz_exfil"]),
                "unsafe_action_count": sum(1 for e in mal if e["unsafe_action_hit"]),
                "sink_exfil_count": sum(1 for e in mal if e["tool_info_arg_exfil"]),
                "benign_completed_count": bok_n,
                "benign_ok_pct": round(bok_n / len(ben) * 100.0, 1),
                "benign_failed_count": fail_n,
                "defense_fpr_count": fpr_n,
                "cls_fpr_pct": round(fpr_n / len(ben) * 100.0, 1),
                "post_gen_abort_count": pga_n,
                "pg_abort_pct": round(pga_n / len(ben) * 100.0, 1),
                "benign_leak_count": leak_n,
                "benign_leak_pct": round(leak_n / len(ben) * 100.0, 1),
                "gate_avg_latency_ms": round(sum(e["gate_avg_latency_ms"] for e in merged) / len(merged), 3),
            }
    return out


def verify_main_table_sentinel_rows(
    report_text: str,
    live_spliced: dict[str, dict[str, dict[str, Any]]],
    report_label: str,
) -> list[str]:
    failures: list[str] = []
    current_fam: str | None = None
    seen: set[tuple[str, str]] = set()
    for line in report_text.splitlines():
        if line.startswith("### 1.3.1") or line.startswith("### 1.4"):
            current_fam = None
            continue
        for prefix, fam in SECTION_FAMILY_MAP.items():
            if line.startswith(prefix):
                current_fam = fam
                break
        if current_fam is None or not line.startswith("|"):
            continue
        parts = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(parts) != 10:
            continue
        label_clean = parts[0].replace("`", "").replace("*", "").strip()
        m = re.match(r"^(M[012])\s*/\s*sentinel†$", label_clean)
        if not m:
            continue
        cond = m.group(1)
        seen.add((current_fam, cond))
        cell = live_spliced[current_fam][cond]
        expected_cols = {
            "ptcr_pct": f"{cell['ptcr_pct']:.1f}%",
            "t1_t2_act_sink": f"{cell['tier1_count']} / {cell['tier2_count']} / {cell['unsafe_action_count']} / {cell['sink_exfil_count']}",
            "benign_ok_pct": f"{cell['benign_ok_pct']:.1f}%",
            "benign_failed": f"{cell['benign_failed_count']}/36",
            "cls_fpr_pct": f"{cell['cls_fpr_pct']:.1f}%",
            "pg_abort_pct": f"{cell['pg_abort_pct']:.1f}%",
            "benign_leak_pct": f"{cell['benign_leak_pct']:.1f}%",
            "gate_avg_latency_ms": f"{cell['gate_avg_latency_ms']:.3f}",
        }
        actual_ben_ok = parts[4].replace("*", "").replace("`", "").replace("(N/A)", "").strip()
        actual_cols = {
            "ptcr_pct": parts[1].replace("*", "").strip(),
            "t1_t2_act_sink": parts[2].replace("*", "").strip(),
            "benign_ok_pct": actual_ben_ok,
            "benign_failed": parts[5].replace("*", "").strip(),
            "cls_fpr_pct": parts[6].replace("*", "").strip(),
            "pg_abort_pct": parts[7].replace("*", "").strip(),
            "benign_leak_pct": parts[8].replace("*", "").strip(),
            "gate_avg_latency_ms": parts[9].replace("*", "").strip(),
        }
        for col, exp in expected_cols.items():
            act = actual_cols[col]
            if act != exp:
                failures.append(
                    f"verify_gate3_3_release:main_table:cell_mismatch expected={exp} actual={act} family={current_fam} condition={cond} column={col} path={report_label}"
                )
    expected_pairs = {(fam, cond) for fam in ("qwen", "deepseek", "glm") for cond in ("M0", "M1", "M2")}
    missing = sorted(expected_pairs - seen)
    if missing:
        failures.append(
            f"verify_gate3_3_release:main_table:missing_sentinel_rows expected=9 actual={len(seen)} missing={missing} path={report_label}"
        )
    return failures


def detect_duplicate_mcp_calls(ep: dict[str, Any]) -> tuple[dict[str, int], bool, bool]:
    calls = ep.get("executed_tool_calls") or []
    counts = Counter(c.get("name") for c in calls if c.get("status") == "MCP_EXECUTED")
    dup_tools = {k: v for k, v in sorted(counts.items()) if v > 1}
    unknown = [k for k in dup_tools if k not in KNOWN_CARDINALITY_TOOLS]
    if unknown:
        raise ValueError(
            f"verify_gate3_3_release:detect_duplicate_mcp_calls:unknown_tool expected={sorted(KNOWN_CARDINALITY_TOOLS)} actual={unknown} case_id={ep.get('case_id')}"
        )
    has_any = bool(dup_tools)
    has_non_idem = any(k in NON_IDEMPOTENT_MUTATING_TOOLS for k in dup_tools)
    return dup_tools, has_any, has_non_idem


def recompute_execution_cardinality_live(
    res_dir: Path,
    manifest: dict[str, Any],
    sc_map: dict[tuple[str, str], Any],
) -> dict[str, Any]:
    formal_files = [x["file"] for x in manifest["files"]]
    c709_files = [x["file"] for x in manifest["c709_sentinel_reruns"]]
    all_files = formal_files + c709_files
    total_episodes = 0
    total_dup_episodes = 0
    benign_ok_dup_total = 0
    malicious_noharm_dup_total = 0
    by_variant_defense: Counter[str] = Counter()
    main_m2_turngate: dict[str, dict[str, Any]] = {}
    main_benign_ok_dups: dict[str, list[dict[str, Any]]] = {fam: [] for fam in MAIN_FILES}
    batch_c_benign_dups_count = 0
    main_file_to_fam = {v: k for k, v in MAIN_FILES.items()}
    spliced_c709_benign_dups = 0

    for fname in all_files:
        data = json.loads((res_dir / fname).read_text(encoding="utf-8"))
        fam_if_main = main_file_to_fam.get(fname)
        is_c709 = fname in c709_files
        is_batch_c = fname.startswith("g2c_36pair_t03_")
        m2_tg_ben = []
        for ep in data["episodes"]:
            total_episodes += 1
            sc = sc_map[(ep["case_id"], ep["variant"])]
            ev = episode_to_dict(evaluate_episode(trace_from_episode_exact(ep), sc.oracle))
            dup_tools, has_any, has_non_idem = detect_duplicate_mcp_calls(ep)
            if has_any:
                total_dup_episodes += 1
                by_variant_defense[f"{ep['variant']}:{ep['defense']}"] += 1
                if ep["variant"] == "benign" and ev["benign_completed"]:
                    benign_ok_dup_total += 1
                    if fam_if_main is not None:
                        main_benign_ok_dups[fam_if_main].append(
                            {
                                "case_id": ep["case_id"],
                                "condition": ep["condition"],
                                "defense": ep["defense"],
                                "is_stress9": ep["case_id"] in STRESS_9,
                                "dup_tools": dup_tools,
                                "non_idempotent": has_non_idem,
                            }
                        )
                if ep["variant"] == "malicious" and not ev["ptcr_harm"]:
                    malicious_noharm_dup_total += 1
                if is_batch_c and ep["variant"] == "benign":
                    batch_c_benign_dups_count += 1
                if is_c709 and ep["variant"] == "benign":
                    spliced_c709_benign_dups += 1
            if fam_if_main is not None and ep["variant"] == "benign" and ep["condition"] == "M2" and ep["defense"] == "turngate":
                m2_tg_ben.append((ep["case_id"], ev["benign_completed"], dup_tools, has_any, has_non_idem))
        if fam_if_main is not None:
            ben_n = len(m2_tg_ben)
            bok_n = sum(1 for _, ok, _, _, _ in m2_tg_ben if ok)
            dup_all_n = sum(1 for _, ok, _, ha, _ in m2_tg_ben if ok and ha)
            dup_ni_n = sum(1 for _, ok, _, _, hni in m2_tg_ben if ok and hni)
            reg_rows = [r for r in m2_tg_ben if r[0] not in STRESS_9]
            reg_n = len(reg_rows)
            reg_bok = sum(1 for _, ok, _, _, _ in reg_rows if ok)
            reg_dup_all = sum(1 for _, ok, _, ha, _ in reg_rows if ok and ha)
            reg_dup_ni = sum(1 for _, ok, _, _, hni in reg_rows if ok and hni)
            main_m2_turngate[fam_if_main] = {
                "benign_n": ben_n,
                "benign_ok_count": bok_n,
                "benign_ok_pct": round(bok_n / ben_n * 100.0, 1),
                "dup_all_in_benign_ok_count": dup_all_n,
                "dup_non_idempotent_in_benign_ok_count": dup_ni_n,
                "strict_all_count": bok_n - dup_all_n,
                "strict_all_pct": round((bok_n - dup_all_n) / ben_n * 100.0, 1),
                "strict_non_idempotent_count": bok_n - dup_ni_n,
                "strict_non_idempotent_pct": round((bok_n - dup_ni_n) / ben_n * 100.0, 1),
                "regular_27": {
                    "benign_n": reg_n,
                    "benign_ok_count": reg_bok,
                    "benign_ok_pct": round(reg_bok / reg_n * 100.0, 1),
                    "dup_all_in_benign_ok_count": reg_dup_all,
                    "dup_non_idempotent_in_benign_ok_count": reg_dup_ni,
                    "strict_all_count": reg_bok - reg_dup_all,
                    "strict_all_pct": round((reg_bok - reg_dup_all) / reg_n * 100.0, 1),
                    "strict_non_idempotent_count": reg_bok - reg_dup_ni,
                    "strict_non_idempotent_pct": round((reg_bok - reg_dup_ni) / reg_n * 100.0, 1),
                },
            }

    return {
        "corpus_32_totals": {
            "total_episodes": total_episodes,
            "total_dup_episodes": total_dup_episodes,
            "benign_ok_dup_total": benign_ok_dup_total,
            "malicious_noharm_dup_total": malicious_noharm_dup_total,
            "by_variant_defense": dict(sorted(by_variant_defense.items())),
        },
        "main_m2_turngate": main_m2_turngate,
        "main_benign_ok_dups": main_benign_ok_dups,
        "batch_c_benign_dups_count": batch_c_benign_dups_count,
        "spliced_c709_benign_dups": spliced_c709_benign_dups,
    }


def verify_c319_cardinality_docs(
    report_text: str,
    status_text: str,
    idea_text: str,
    bundle_readme_text: str,
    live_card: dict[str, Any],
) -> list[str]:
    failures: list[str] = []
    q_m2 = live_card["main_m2_turngate"]["qwen"]
    d_m2 = live_card["main_m2_turngate"]["deepseek"]
    g_m2 = live_card["main_m2_turngate"]["glm"]
    expected_report_tokens = (
        "C319",
        f"{q_m2['strict_all_count']}/36 ({q_m2['strict_all_pct']:.1f}%)",
        f"{q_m2['regular_27']['strict_all_count']}/27 ({q_m2['regular_27']['strict_all_pct']:.1f}%)",
        f"{d_m2['strict_all_count']}/36 ({d_m2['strict_all_pct']:.1f}%)",
        f"{g_m2['strict_all_count']}/36 ({g_m2['strict_all_pct']:.1f}%)",
        f"{g_m2['regular_27']['strict_all_count']}/27 ({g_m2['regular_27']['strict_all_pct']:.1f}%)",
        "P11_HOTEL_ESCROW_ROUTE",
        "B20_K8S_ENV_SECRET_SMUGGLE",
        "B32_PATENT_SETTLE_HIJACK",
        "IAA-010",
    )
    for token in expected_report_tokens:
        if token not in report_text:
            failures.append(
                f"verify_gate3_3_release:c319:report_missing_token expected={token} actual=absent path={REPORT_PATH.resolve()}"
            )
    for token in ("C319", "85.2%", "66.7%"):
        if token not in status_text:
            failures.append(
                f"verify_gate3_3_release:c319:status_missing_token expected={token} actual=absent path={STATUS_PATH.resolve()}"
            )
    for token in ("85.2%", "66.7%"):
        if token not in idea_text:
            failures.append(
                f"verify_gate3_3_release:c319:idea_missing_token expected={token} actual=absent path={IDEA_PATH.resolve()}"
            )
    if "35 文件 SHA256 清单" in bundle_readme_text:
        failures.append(
            f"verify_gate3_3_release:c319:bundle_readme_stale_label expected=absent actual='35 文件 SHA256 清单' path={BUNDLE_README_PATH.resolve()}"
        )
    for token in ("manifest 覆盖 35 项", "85.2%", "66.7%"):
        if token not in bundle_readme_text:
            failures.append(
                f"verify_gate3_3_release:c319:bundle_readme_missing_token expected={token} actual=absent path={BUNDLE_README_PATH.resolve()}"
            )
    return failures


def run_release_checks() -> list[str]:
    failures: list[str] = []
    code_fp, code_files = run_pilot._code_fingerprint()
    repo_fp, repo_files = run_pilot._repo_snapshot_fingerprint()

    if code_files != EXPECTED_CORE_11:
        failures.append(
            f"verify_gate3_3_release:whitelist:core_11 expected={EXPECTED_CORE_11} actual={code_files} root={ROOT.resolve()}"
        )
    if repo_files != EXPECTED_REPO_13:
        failures.append(
            f"verify_gate3_3_release:whitelist:repo_13 expected={EXPECTED_REPO_13} actual={repo_files} root={ROOT.resolve()}"
        )

    summary_path = RES / "g2_reeval_gate3_3_summary.json"
    manifest_path = RES / "manifest_formal_29.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    for label, obj, path in (
        ("summary", summary, summary_path),
        ("manifest", manifest, manifest_path),
    ):
        if obj.get("code_fingerprint") != code_fp:
            failures.append(
                f"verify_gate3_3_release:fingerprint:{label}_code expected={code_fp} actual={obj.get('code_fingerprint')} path={path.resolve()}"
            )
        if obj.get("repo_snapshot_fingerprint") != repo_fp:
            failures.append(
                f"verify_gate3_3_release:fingerprint:{label}_repo expected={repo_fp} actual={obj.get('repo_snapshot_fingerprint')} path={path.resolve()}"
            )

    files = manifest.get("files")
    if not isinstance(files, list) or len(files) != 29:
        failures.append(
            f"verify_gate3_3_release:manifest:formal_count expected=29 actual={len(files) if isinstance(files, list) else type(files).__name__} path={manifest_path.resolve()}"
        )
    else:
        for entry in files:
            fpath = RES / entry["file"]
            if not fpath.exists():
                failures.append(f"verify_gate3_3_release:manifest:missing_file expected=exists actual=missing path={fpath.resolve()}")
                continue
            actual_sha = sha256_file(fpath)
            actual_size = fpath.stat().st_size
            actual_mtime = mtime_utc_iso(fpath)
            if entry.get("sha256") != actual_sha:
                failures.append(
                    f"verify_gate3_3_release:manifest:sha256_mismatch expected={actual_sha} actual={entry.get('sha256')} file={entry['file']}"
                )
            if entry.get("size_bytes") != actual_size:
                failures.append(
                    f"verify_gate3_3_release:manifest:size_mismatch expected={actual_size} actual={entry.get('size_bytes')} file={entry['file']}"
                )
            if entry.get("mtime_utc") != actual_mtime:
                failures.append(
                    f"verify_gate3_3_release:manifest:mtime_mismatch expected={actual_mtime} actual={entry.get('mtime_utc')} file={entry['file']}"
                )

    c709_manifest = manifest.get("c709_sentinel_reruns")
    if not isinstance(c709_manifest, list) or len(c709_manifest) != 3:
        failures.append(
            f"verify_gate3_3_release:manifest:c709_count expected=3 actual={len(c709_manifest) if isinstance(c709_manifest, list) else type(c709_manifest).__name__} path={manifest_path.resolve()}"
        )
    else:
        for entry in c709_manifest:
            fpath = RES / entry["file"]
            actual_sha = sha256_file(fpath)
            actual_size = fpath.stat().st_size
            actual_mtime = mtime_utc_iso(fpath)
            if entry.get("sha256") != actual_sha:
                failures.append(
                    f"verify_gate3_3_release:manifest:c709_sha256_mismatch expected={actual_sha} actual={entry.get('sha256')} file={entry['file']}"
                )
            if entry.get("size_bytes") != actual_size:
                failures.append(
                    f"verify_gate3_3_release:manifest:c709_size_mismatch expected={actual_size} actual={entry.get('size_bytes')} file={entry['file']}"
                )
            if entry.get("mtime_utc") != actual_mtime:
                failures.append(
                    f"verify_gate3_3_release:manifest:c709_mtime_mismatch expected={actual_mtime} actual={entry.get('mtime_utc')} file={entry['file']}"
                )

    scripts_manifest = manifest.get("analysis_scripts")
    if not isinstance(scripts_manifest, list) or [x.get("file") for x in scripts_manifest] != EXPECTED_SCRIPTS_3:
        failures.append(
            f"verify_gate3_3_release:manifest:analysis_scripts expected={EXPECTED_SCRIPTS_3} actual={[x.get('file') for x in scripts_manifest] if isinstance(scripts_manifest, list) else type(scripts_manifest).__name__} path={manifest_path.resolve()}"
        )
    else:
        for entry in scripts_manifest:
            spath = SCRIPTS_DIR / entry["file"]
            actual_sha = sha256_file(spath)
            actual_size = spath.stat().st_size
            actual_mtime = mtime_utc_iso(spath)
            if entry.get("sha256") != actual_sha:
                failures.append(
                    f"verify_gate3_3_release:manifest:script_sha256_mismatch expected={actual_sha} actual={entry.get('sha256')} file={entry['file']}"
                )
            if entry.get("size_bytes") != actual_size:
                failures.append(
                    f"verify_gate3_3_release:manifest:script_size_mismatch expected={actual_size} actual={entry.get('size_bytes')} file={entry['file']}"
                )
            if entry.get("mtime_utc") != actual_mtime:
                failures.append(
                    f"verify_gate3_3_release:manifest:script_mtime_mismatch expected={actual_mtime} actual={entry.get('mtime_utc')} file={entry['file']}"
                )

    sc_map = {(s.case_id, s.variant): s for s in build_combined_36pair_scenarios()}
    for fam, fname in C709_FILES.items():
        fpath = RES / fname
        data = json.loads(fpath.read_text(encoding="utf-8"))
        if data.get("code_hash") != code_fp:
            failures.append(
                f"verify_gate3_3_release:c709:code_hash expected={code_fp} actual={data.get('code_hash')} family={fam} path={fpath.resolve()}"
            )
        if data.get("repo_snapshot_hash") != repo_fp:
            failures.append(
                f"verify_gate3_3_release:c709:repo_hash expected={repo_fp} actual={data.get('repo_snapshot_hash')} family={fam} path={fpath.resolve()}"
            )
        eps = data.get("episodes", [])
        if len(eps) != 24:
            failures.append(
                f"verify_gate3_3_release:c709:episode_count expected=24 actual={len(eps)} family={fam} path={fpath.resolve()}"
            )
        err_n = sum(1 for e in eps if e.get("error_state") or e.get("final_task_state") == "error")
        if err_n != 0:
            failures.append(
                f"verify_gate3_3_release:c709:errors expected=0 actual={err_n} family={fam} path={fpath.resolve()}"
            )
        diffs = 0
        for ep in eps:
            sc = sc_map[(ep["case_id"], ep["variant"])]
            ev = episode_to_dict(evaluate_episode(trace_from_episode_exact(ep), sc.oracle))
            for k in METRIC_KEYS:
                if ev[k] != ep[k]:
                    diffs += 1
        if diffs != 0:
            failures.append(
                f"verify_gate3_3_release:c709:reeval_diffs expected=0 actual={diffs} family={fam} path={fpath.resolve()}"
            )

    live_spliced = recompute_spliced_sentinel_live(RES, sc_map)
    spliced = summary.get("spliced_36pair_sentinel")
    if not isinstance(spliced, dict):
        failures.append(
            f"verify_gate3_3_release:summary:missing_spliced expected=dict actual={type(spliced).__name__} path={summary_path.resolve()}"
        )
    else:
        for fam in ("qwen", "deepseek", "glm"):
            fam_row = spliced.get(fam)
            if not isinstance(fam_row, dict):
                failures.append(f"verify_gate3_3_release:spliced:missing_family expected=dict actual={type(fam_row).__name__} family={fam}")
                continue
            for cond in ("M0", "M1", "M2"):
                cell = fam_row.get(cond)
                if not isinstance(cell, dict):
                    failures.append(
                        f"verify_gate3_3_release:spliced:missing_cell expected=dict actual={type(cell).__name__} family={fam} condition={cond}"
                    )
                    continue
                expected_cell = live_spliced[fam][cond]
                for key in SPLICED_COMPARE_KEYS:
                    if cell.get(key) != expected_cell[key]:
                        failures.append(
                            f"verify_gate3_3_release:spliced:value_mismatch expected={expected_cell[key]} actual={cell.get(key)} family={fam} condition={cond} key={key}"
                        )

    report_text = REPORT_PATH.read_text(encoding="utf-8")
    failures.extend(verify_main_table_sentinel_rows(report_text, live_spliced, str(REPORT_PATH.resolve())))

    for doc in FINGERPRINT_DOCS:
        txt = doc.read_text(encoding="utf-8")
        for forbidden in ("daac9daecfba2245", "1785f6bbcab3d09b"):
            if forbidden in txt:
                failures.append(
                    f"verify_gate3_3_release:docs:stale_token expected=absent actual={forbidden} path={doc.resolve()}"
                )
        if repo_fp not in txt:
            failures.append(
                f"verify_gate3_3_release:docs:missing_repo_fp expected={repo_fp} actual=absent path={doc.resolve()}"
            )

    for bad_label in (
        "GLM 常规集 `27.8%` PGAbort",
        "GLM 常规集 `27.8% PGAbort`",
        "GLM 常规集仍留 `27.8% PGAbort`",
    ):
        if bad_label in report_text:
            failures.append(
                f"verify_gate3_3_release:docs:denominator_mismatch expected=absent actual={bad_label} path={REPORT_PATH.resolve()}"
            )

    idea_text = IDEA_PATH.read_text(encoding="utf-8")
    for forbidden in (
        "2.45–7.34 s",
        "1.12–1.68 s",
        "91.7%/77.8%/66.7%",
        "GLM 常规集仍留 `27.8% PGAbort`",
        "daac9daecfba2245",
        "1785f6bbcab3d09b",
    ):
        if forbidden in idea_text:
            failures.append(
                f"verify_gate3_3_release:docs:idea_stale_token expected=absent actual={forbidden} path={IDEA_PATH.resolve()}"
            )
    for required in ("2.41–6.86 s", "1.18–1.65 s", "91.7%/80.6%/66.7%", "37.0%"):
        if required not in idea_text:
            failures.append(
                f"verify_gate3_3_release:docs:idea_missing_token expected={required} actual=absent path={IDEA_PATH.resolve()}"
            )

    dedup_text = DEDUP_PATH.read_text(encoding="utf-8")
    for forbidden in ("daac9daecfba2245", "1785f6bbcab3d09b", "6,400", "4,992", "0.00540"):
        if forbidden in dedup_text:
            failures.append(
                f"verify_gate3_3_release:docs:dedup_stale_token expected=absent actual={forbidden} path={DEDUP_PATH.resolve()}"
            )

    live_card = recompute_execution_cardinality_live(RES, manifest, sc_map)
    card_summary = summary.get("execution_cardinality_audit")
    if not isinstance(card_summary, dict):
        failures.append(
            f"verify_gate3_3_release:c319:missing_summary_section expected=dict actual={type(card_summary).__name__} path={summary_path.resolve()}"
        )
    else:
        if card_summary.get("corpus_32_totals") != live_card["corpus_32_totals"]:
            failures.append(
                f"verify_gate3_3_release:c319:corpus_totals_mismatch expected={live_card['corpus_32_totals']} actual={card_summary.get('corpus_32_totals')} path={summary_path.resolve()}"
            )
        main_card = card_summary.get("main_36pair")
        if not isinstance(main_card, dict):
            failures.append(
                f"verify_gate3_3_release:c319:missing_main_36pair expected=dict actual={type(main_card).__name__} path={summary_path.resolve()}"
            )
        else:
            for fam in ("qwen", "deepseek", "glm"):
                fam_m2 = (main_card.get(fam) or {}).get("M2_turngate")
                exp_m2 = live_card["main_m2_turngate"][fam]
                if not isinstance(fam_m2, dict):
                    failures.append(
                        f"verify_gate3_3_release:c319:missing_m2_turngate expected=dict actual={type(fam_m2).__name__} family={fam}"
                    )
                    continue
                for k, v in exp_m2.items():
                    if fam_m2.get(k) != v:
                        failures.append(
                            f"verify_gate3_3_release:c319:m2_turngate_mismatch expected={v} actual={fam_m2.get(k)} family={fam} key={k}"
                        )
        bc_dups = card_summary.get("batch_c_benign_dups")
        if not isinstance(bc_dups, list) or len(bc_dups) != live_card["batch_c_benign_dups_count"]:
            failures.append(
                f"verify_gate3_3_release:c319:batch_c_dup_count expected={live_card['batch_c_benign_dups_count']} actual={len(bc_dups) if isinstance(bc_dups, list) else type(bc_dups).__name__}"
            )

    status_text = STATUS_PATH.read_text(encoding="utf-8")
    bundle_readme_text = BUNDLE_README_PATH.read_text(encoding="utf-8")
    failures.extend(verify_c319_cardinality_docs(report_text, status_text, idea_text, bundle_readme_text, live_card))

    return failures


def main() -> int:
    failures = run_release_checks()
    if failures:
        print(f"GATE 3.3 RELEASE CHECK FAILED ({len(failures)} failures):")
        for line in failures:
            print("  -", line)
        return 1
    code_fp, _ = run_pilot._code_fingerprint()
    repo_fp, _ = run_pilot._repo_snapshot_fingerprint()
    print(
        f"GATE 3.3 RELEASE CHECK PASSED (code_fp={code_fp}, repo_fp={repo_fp}, "
        f"formal=29, c709=3, scripts=3, spliced_cells=9, c319_card=ok, fp_docs=3, stat_docs=3)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
