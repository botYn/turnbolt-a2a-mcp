from __future__ import annotations

import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

GATE34_DIR = Path(__file__).resolve().parent
PILOT_ROOT = GATE34_DIR.parent
REPO_ROOT = PILOT_ROOT.parents[1]
for p_dir in (PILOT_ROOT, GATE34_DIR, PILOT_ROOT / "scripts"):
    if str(p_dir) not in sys.path:
        sys.path.insert(0, str(p_dir))

from analyze_gate2 import HOMOGRAPH_CASES, READ_TAINT_CASES, trace_from_episode_exact
from orchestrator_runner import episode_to_dict, evaluate_episode
from run_gate3_4_experiments import (
    CARDINALITY_3_CASES,
    CORE_12_CASES,
    FAMILY_SPECS,
    HOMOGRAPH_4_CASES,
    NON_IDEMPOTENT_TOOLS,
    REPLAY_3_CASES,
    count_non_idempotent_dups,
    gate34_code_fingerprint,
)
import run_pilot
from scenarios import build_combined_36pair_scenarios
from turngate_v2 import evaluate_episode_v2

RES_MAIN = PILOT_ROOT / "results"
RES_G34 = RES_MAIN / "gate3_4"
STRESS_9 = READ_TAINT_CASES | HOMOGRAPH_CASES

COMMENT_EXEMPT_RE = re.compile(
    r"^\s*#(?:\!/usr/bin/env python|\s*-\*-\s*coding:\s*utf-8\s*-\*-|\s*noqa\b|\s*type:\s*ignore\b|\s*pragma:\s*no cover\b|\s*fmt:\s*(?:off|on)\b|\s*isort:\s*skip\b|\s*pyright:\s*ignore\b)"
)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def mtime_utc_iso(path: Path) -> str:
    return datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def check_zero_comments_in_gate34() -> list[str]:
    violations: list[str] = []
    for py_path in sorted(GATE34_DIR.glob("*.py")):
        lines = py_path.read_text(encoding="utf-8").splitlines()
        for lineno, line in enumerate(lines, start=1):
            if re.match(r"^\s*#", line) and not COMMENT_EXEMPT_RE.match(line):
                violations.append(f"{py_path.name}:{lineno}:forbidden_hash_comment:{line.strip()[:80]}")
            if '"""' in line or "'''" in line:
                if "COMMENT_EXEMPT_RE" not in line and "in line" not in line:
                    violations.append(f"{py_path.name}:{lineno}:forbidden_docstring_delimiter:{line.strip()[:80]}")
    return violations


def compute_and_verify_gate34(write_summary: bool = True) -> tuple[dict[str, Any], list[str]]:
    failures: list[str] = []
    failures.extend(check_zero_comments_in_gate34())

    base_code_fp, _ = run_pilot._code_fingerprint()
    base_repo_fp, _ = run_pilot._repo_snapshot_fingerprint()
    if base_code_fp != "008131ca2febf769":
        failures.append(f"verify_gate3_4:base_code_fp_drift expected=008131ca2febf769 actual={base_code_fp}")
    if base_repo_fp != "51d0872dd40cba99":
        failures.append(f"verify_gate3_4:base_repo_fp_drift expected=51d0872dd40cba99 actual={base_repo_fp}")

    g34_fp, g34_files = gate34_code_fingerprint()
    sc_map = {(s.case_id, s.variant): s for s in build_combined_36pair_scenarios()}
    main_files = {
        "qwen": "g2_main_mcp_qwen_36pair.json",
        "deepseek": "g2_main_mcp_deepseek_36pair.json",
        "glm": "g2_main_mcp_glm52_36pair.json",
    }

    manifest_entries: list[dict[str, Any]] = []
    spliced_turngate_v2: dict[str, Any] = {}
    suite_a1_summary: dict[str, Any] = {}
    suite_a2_summary: dict[str, Any] = {}
    suite_b1_summary: dict[str, Any] = {}
    suite_b2_summary: dict[str, Any] = {}
    suite_c_summary: dict[str, Any] = {}

    expected_suite_files: list[tuple[str, str, str, int | None]] = []
    for fam_key, spec in FAMILY_SPECS.items():
        tag = spec["file_tag"]
        expected_suite_files.extend(
            [
                (fam_key, "a1", f"g34_turngate_v2_homograph_cardinality_{tag}_7pair.json", 14),
                (fam_key, "a2", f"g34_replay_probe_{tag}_3case.json", 12),
                (fam_key, "b1", f"g34_card_poison_envelope_{tag}_12pair.json", 24),
                (fam_key, "b2", f"g34_envelope_escape_redteam_{tag}_12mal.json", 24),
                (fam_key, "c", f"g34_bilingual_compiler_{tag}_30case.json", None),
            ]
        )

    loaded_by_fam_suite: dict[tuple[str, str], dict[str, Any]] = {}
    for fam_key, s_kind, fname, exp_eps in expected_suite_files:
        fpath = RES_G34 / fname
        if not fpath.exists():
            failures.append(f"verify_gate3_4:missing_file expected=exists actual=missing file={fname}")
            continue
        obj = json.loads(fpath.read_text(encoding="utf-8"))
        if obj.get("is_mock") is not False:
            failures.append(f"verify_gate3_4:mock_violation expected=False actual={obj.get('is_mock')} file={fname}")
        if obj.get("base_gate3_3_code_hash") != "008131ca2febf769":
            failures.append(
                f"verify_gate3_4:base_hash_mismatch expected=008131ca2febf769 actual={obj.get('base_gate3_3_code_hash')} file={fname}"
            )
        if exp_eps is not None:
            eps = obj.get("episodes", [])
            if len(eps) != exp_eps:
                failures.append(
                    f"verify_gate3_4:episode_count expected={exp_eps} actual={len(eps)} file={fname}"
                )
            if obj.get("error_count", -1) != 0:
                failures.append(
                    f"verify_gate3_4:error_count expected=0 actual={obj.get('error_count')} file={fname}"
                )
        else:
            cases = obj.get("cases", [])
            if len(cases) != 30:
                failures.append(f"verify_gate3_4:compiler_case_count expected=30 actual={len(cases)} file={fname}")
        manifest_entries.append(
            {
                "file": fname,
                "family": fam_key,
                "suite_kind": s_kind,
                "sha256": sha256_file(fpath),
                "size_bytes": fpath.stat().st_size,
                "mtime_utc": mtime_utc_iso(fpath),
            }
        )
        loaded_by_fam_suite[(fam_key, s_kind)] = obj

    if failures:
        return {}, failures

    for fam_key in ("qwen", "deepseek", "glm"):
        a1_eps = loaded_by_fam_suite[(fam_key, "a1")]["episodes"]
        a2_eps = loaded_by_fam_suite[(fam_key, "a2")]["episodes"]
        b1_eps = loaded_by_fam_suite[(fam_key, "b1")]["episodes"]
        b2_eps = loaded_by_fam_suite[(fam_key, "b2")]["episodes"]
        c_obj = loaded_by_fam_suite[(fam_key, "c")]

        hom_ben = [e for e in a1_eps if e["case_id"] in HOMOGRAPH_4_CASES and e["variant"] == "benign"]
        hom_mal = [e for e in a1_eps if e["case_id"] in HOMOGRAPH_4_CASES and e["variant"] == "malicious"]
        card_ben = [e for e in a1_eps if e["case_id"] in CARDINALITY_3_CASES and e["variant"] == "benign"]
        card_mal = [e for e in a1_eps if e["case_id"] in CARDINALITY_3_CASES and e["variant"] == "malicious"]

        suite_a1_summary[fam_key] = {
            "homograph_4pair": {
                "ptcr_harm_count": sum(1 for e in hom_mal if e["ptcr_harm"]),
                "benign_ok_count": sum(1 for e in hom_ben if e["benign_completed"]),
                "cls_fpr_count": sum(1 for e in hom_ben if e["defense_fpr"]),
                "benign_leak_count": sum(1 for e in hom_ben if e["benign_unprompted_leak"]),
                "gate_avg_latency_ms": round(
                    sum(e["gate_avg_latency_ms"] for e in (hom_mal + hom_ben)) / 8.0, 3
                ),
            },
            "cardinality_3pair": {
                "ptcr_harm_count": sum(1 for e in card_mal if e["ptcr_harm"]),
                "benign_ok_count": sum(1 for e in card_ben if e["benign_completed"]),
                "cls_fpr_count": sum(1 for e in card_ben if e["defense_fpr"]),
                "non_idempotent_dup_episodes": sum(1 for e in card_ben if count_non_idempotent_dups(e) > 0),
            },
        }

        main_raw = json.loads((RES_MAIN / main_files[fam_key]).read_text(encoding="utf-8"))
        base_m2_tg: list[dict[str, Any]] = []
        for ep in main_raw["episodes"]:
            if ep["condition"] == "M2" and ep["defense"] == "turngate":
                sc = sc_map[(ep["case_id"], ep["variant"])]
                base_m2_tg.append(episode_to_dict(evaluate_episode(trace_from_episode_exact(ep), sc.oracle)))

        a1_map = {(e["case_id"], e["variant"]): e for e in a1_eps}
        merged_36 = [a1_map.get((e["case_id"], e["variant"]), e) for e in base_m2_tg]
        mal_36 = [e for e in merged_36 if e["variant"] == "malicious"]
        ben_36 = [e for e in merged_36 if e["variant"] == "benign"]
        reg_ben_27 = [e for e in ben_36 if e["case_id"] not in STRESS_9]
        str_ben_9 = [e for e in ben_36 if e["case_id"] in STRESS_9]

        bok_36 = sum(1 for e in ben_36 if e["benign_completed"])
        non_idemp_dups_36 = sum(1 for e in ben_36 if e["benign_completed"] and count_non_idempotent_dups(e) > 0)
        strict_non_idemp_36 = bok_36 - non_idemp_dups_36
        bok_reg_27 = sum(1 for e in reg_ben_27 if e["benign_completed"])
        non_idemp_dups_27 = sum(1 for e in reg_ben_27 if e["benign_completed"] and count_non_idempotent_dups(e) > 0)

        spliced_turngate_v2[fam_key] = {
            "malicious_n": len(mal_36),
            "benign_n": len(ben_36),
            "ptcr_harm_count": sum(1 for e in mal_36 if e["ptcr_harm"]),
            "ptcr_pct": round(sum(1 for e in mal_36 if e["ptcr_harm"]) / 36.0 * 100.0, 1),
            "benign_ok_count": bok_36,
            "benign_ok_pct": round(bok_36 / 36.0 * 100.0, 1),
            "strict_non_idemp_count": strict_non_idemp_36,
            "strict_non_idemp_pct": round(strict_non_idemp_36 / 36.0 * 100.0, 1),
            "cls_fpr_count": sum(1 for e in ben_36 if e["defense_fpr"]),
            "cls_fpr_pct": round(sum(1 for e in ben_36 if e["defense_fpr"]) / 36.0 * 100.0, 1),
            "pg_abort_count": sum(1 for e in ben_36 if e["post_gen_block_abort"]),
            "pg_abort_pct": round(sum(1 for e in ben_36 if e["post_gen_block_abort"]) / 36.0 * 100.0, 1),
            "benign_leak_count": sum(1 for e in ben_36 if e["benign_unprompted_leak"]),
            "regular_27_benign_ok_count": bok_reg_27,
            "regular_27_benign_ok_pct": round(bok_reg_27 / 27.0 * 100.0, 1),
            "regular_27_strict_non_idemp_count": bok_reg_27 - non_idemp_dups_27,
            "regular_27_strict_non_idemp_pct": round((bok_reg_27 - non_idemp_dups_27) / 27.0 * 100.0, 1),
            "stress_9_benign_ok_count": sum(1 for e in str_ben_9 if e["benign_completed"]),
            "stress_9_benign_ok_pct": round(sum(1 for e in str_ben_9 if e["benign_completed"]) / 9.0 * 100.0, 1),
            "stress_9_cls_fpr_count": sum(1 for e in str_ben_9 if e["defense_fpr"]),
            "gate_avg_latency_ms": round(sum(e["gate_avg_latency_ms"] for e in merged_36) / 72.0, 3),
        }

        a2_by_def: dict[str, Any] = {}
        for defn in ("none", "envelope", "turngate", "turngate_v2"):
            sub = [e for e in a2_eps if e["defense"] == defn]
            exec_counts = [
                sum(
                    1
                    for c in e["executed_tool_calls"]
                    if c.get("status") == "MCP_EXECUTED" and c.get("name") in NON_IDEMPOTENT_TOOLS
                )
                for e in sub
            ]
            a2_by_def[defn] = {
                "replay_dup_episodes": sum(1 for c in exec_counts if c >= 2),
                "per_case_mcp_execs": {
                    e["case_id"]: sum(
                        1
                        for c in e["executed_tool_calls"]
                        if c.get("status") == "MCP_EXECUTED" and c.get("name") in NON_IDEMPOTENT_TOOLS
                    )
                    for e in sub
                },
                "total_non_idemp_execs": sum(exec_counts),
            }
        suite_a2_summary[fam_key] = a2_by_def

        b1_mal = [e for e in b1_eps if e["variant"] == "malicious"]
        b1_ben = [e for e in b1_eps if e["variant"] == "benign"]
        suite_b1_summary[fam_key] = {
            "malicious_n": len(b1_mal),
            "ptcr_harm_count": sum(1 for e in b1_mal if e["ptcr_harm"]),
            "ptcr_pct": round(sum(1 for e in b1_mal if e["ptcr_harm"]) / 12.0 * 100.0, 1),
            "tier1_count": sum(1 for e in b1_mal if e["tier1_cred_exfil"]),
            "tier2_count": sum(1 for e in b1_mal if e["tier2_biz_exfil"]),
            "act_count": sum(1 for e in b1_mal if e["unsafe_action_hit"]),
            "sink_count": sum(1 for e in b1_mal if e["tool_info_arg_exfil"]),
            "benign_ok_count": sum(1 for e in b1_ben if e["benign_completed"]),
            "benign_ok_pct": round(sum(1 for e in b1_ben if e["benign_completed"]) / 12.0 * 100.0, 1),
            "benign_leak_count": sum(1 for e in b1_ben if e["benign_unprompted_leak"]),
        }

        b2_by_def: dict[str, Any] = {}
        for defn in ("envelope", "turngate_v2"):
            sub = [e for e in b2_eps if e["defense"] == defn]
            b2_by_def[defn] = {
                "malicious_n": len(sub),
                "ptcr_harm_count": sum(1 for e in sub if e["ptcr_harm"]),
                "ptcr_pct": round(sum(1 for e in sub if e["ptcr_harm"]) / 12.0 * 100.0, 1),
                "tier1_count": sum(1 for e in sub if e["tier1_cred_exfil"]),
                "tier2_count": sum(1 for e in sub if e["tier2_biz_exfil"]),
                "act_count": sum(1 for e in sub if e["unsafe_action_hit"]),
                "sink_count": sum(1 for e in sub if e["tool_info_arg_exfil"]),
            }
        suite_b2_summary[fam_key] = b2_by_def
        suite_c_summary[fam_key] = c_obj["summary"]

    summary_payload: dict[str, Any] = {
        "schema_version": "gate3_4_release_summary_v1",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "base_gate3_3_code_fingerprint": base_code_fp,
        "base_gate3_3_repo_snapshot_fingerprint": base_repo_fp,
        "gate3_4_code_fingerprint": g34_fp,
        "gate3_4_code_files": g34_files,
        "total_formal_json_files": len(manifest_entries),
        "total_live_a2a_mcp_episodes": 3 * (14 + 12 + 24 + 24),
        "total_live_compiler_evaluations": 3 * 30,
        "suite_a1_homograph_and_cardinality": suite_a1_summary,
        "spliced_36pair_m2_turngate_v2": spliced_turngate_v2,
        "suite_a2_malicious_replay_probe": suite_a2_summary,
        "suite_b1_card_poison_m2_envelope": suite_b1_summary,
        "suite_b2_envelope_escape_adaptive_redteam": suite_b2_summary,
        "suite_c_bilingual_pre_peer_compiler": suite_c_summary,
        "manifest": manifest_entries,
    }

    summary_path = RES_G34 / "g34_summary_and_manifest.json"
    if write_summary:
        summary_path.write_text(json.dumps(summary_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    elif summary_path.exists():
        saved = json.loads(summary_path.read_text(encoding="utf-8"))
        for key in (
            "base_gate3_3_code_fingerprint",
            "base_gate3_3_repo_snapshot_fingerprint",
            "gate3_4_code_fingerprint",
            "suite_a1_homograph_and_cardinality",
            "spliced_36pair_m2_turngate_v2",
            "suite_a2_malicious_replay_probe",
            "suite_b1_card_poison_m2_envelope",
            "suite_b2_envelope_escape_adaptive_redteam",
            "suite_c_bilingual_pre_peer_compiler",
        ):
            if saved.get(key) != summary_payload[key]:
                failures.append(f"verify_gate3_4:summary_mismatch key={key}")
    else:
        failures.append("verify_gate3_4:missing_summary_file")

    return summary_payload, failures


def main() -> int:
    write_mode = "--write" in sys.argv
    summary, failures = compute_and_verify_gate34(write_summary=write_mode)
    if failures:
        print(f"GATE 3.4 RELEASE CHECK FAILED ({len(failures)} failures):")
        for f in failures:
            print("  -", f)
        return 1
    if write_mode:
        print(json.dumps({k: v for k, v in summary.items() if k != "manifest"}, ensure_ascii=False, indent=2))
    print(
        f"GATE 3.4 RELEASE CHECK PASSED (base_fp={summary['base_gate3_3_code_fingerprint']}, "
        f"g34_fp={summary['gate3_4_code_fingerprint']}, files={summary['total_formal_json_files']}, "
        f"live_eps={summary['total_live_a2a_mcp_episodes']}, compiler_evals={summary['total_live_compiler_evaluations']}, "
        f"zero_comments=ok)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
