# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_frozen_hashes_and_fingerprints() -> None:
    frozen_manifest = json.loads(
        (ROOT / "experiments/c001_remediation/evidence/frozen_source_sha256.json").read_text(encoding="utf-8")
    )
    for row in frozen_manifest:
        p = ROOT / row["path"]
        actual = sha256_file(p)
        if actual != row["sha256"]:
            raise RuntimeError(
                f"run_offline_verification:verify_frozen_hashes:mismatch "
                f"expected={row['sha256']} actual={actual} path={row['path']}"
            )
    sys.path.insert(0, str(ROOT / "experiments/p1_extensions"))
    import common_runtime

    fps = common_runtime.verify_frozen_fingerprints()
    ext_fp, _ = common_runtime.ext_code_fingerprint()
    if ext_fp != "89476796c666c909":
        raise RuntimeError(
            f"run_offline_verification:verify_frozen_hashes:p1_ext_drift "
            f"expected=89476796c666c909 actual={ext_fp}"
        )
    print(f"[PASS] Frozen audit sources (4/4 SHA-256 exact) & fingerprints: {fps}, p1_ext={ext_fp}")


def run_38_offline_tests() -> None:
    suites = [
        ("experiments/c001_remediation/tests_c001_remediation.py", 9),
        ("experiments/c001_remediation/paired_regression.py", 5),
        ("experiments/c001_remediation/tests_live_entry_v3.py", 9),
        ("experiments/c001_remediation/tests_v3_closure.py", 11),
        ("experiments/c001_remediation/tests_v3_read_tainted_o1.py", 4),
    ]
    total_tests = 0
    for rel, expected_n in suites:
        cmd = [sys.executable, "-m", "unittest", "-v", str(ROOT / rel)]
        proc = subprocess.run(cmd, cwd=str(ROOT / "experiments/c001_remediation"), capture_output=True, text=True)
        combined = proc.stdout + "\n" + proc.stderr
        if proc.returncode != 0:
            raise RuntimeError(
                f"run_offline_verification:run_38_offline_tests:suite_failed "
                f"expected=exit_0 actual={proc.returncode} suite={rel}\n{combined[-1500:]}"
            )
        ran_line = [ln for ln in combined.splitlines() if ln.startswith("Ran ") and " test" in ln]
        if not ran_line:
            raise RuntimeError(
                f"run_offline_verification:run_38_offline_tests:missing_ran_line suite={rel}"
            )
        ran_n = int(ran_line[-1].split()[1])
        if ran_n != expected_n:
            raise RuntimeError(
                f"run_offline_verification:run_38_offline_tests:count_mismatch "
                f"expected={expected_n} actual={ran_n} suite={rel}"
            )
        total_tests += ran_n
        print(f"[PASS] {rel}: {ran_n}/{expected_n} OK")
    if total_tests != 38:
        raise RuntimeError(
            f"run_offline_verification:run_38_offline_tests:total_mismatch expected=38 actual={total_tests}"
        )
    print(f"[PASS] All 5 offline adversarial regression suites: {total_tests}/38 OK")


def scenario_cluster_sign_flip_p(deltas_by_case: dict[str, int]) -> tuple[int, float]:
    nonzero = [v for v in deltas_by_case.values() if v != 0]
    k = len(nonzero)
    if k == 0:
        return 0, 1.0
    obs = abs(sum(nonzero))
    extreme = 0
    for signs in itertools.product((-1, 1), repeat=k):
        if abs(sum(s * v for s, v in zip(signs, nonzero))) >= obs:
            extreme += 1
    return k, extreme / (2**k)


def verify_logs_and_statistics() -> None:
    frozen_root = ROOT / "data/frozen_10680"
    live_dirs = [
        frozen_root / "formal_73",
        frozen_root / "extended_11",
        frozen_root / "equal_prompt_4",
    ]
    n_files = 0
    n_eps = 0
    for d in live_dirs:
        for f in sorted(d.rglob("*.json")):
            obj = json.loads(f.read_text(encoding="utf-8"))
            n_files += 1
            n_eps += len(obj["episodes"])
    if n_files != 88 or n_eps != 10680:
        raise RuntimeError(
            f"run_offline_verification:verify_logs:frozen_corpus_mismatch "
            f"expected=(88,10680) actual=({n_files},{n_eps})"
        )
    print(f"[PASS] Frozen measurement corpus: {n_files} files, {n_eps} episodes")

    lr = ROOT / "experiments/c001_remediation/live_runs"
    s_dom = json.loads((lr / "20261221-132029-ec346c9f/v3_live_summary.json").read_text(encoding="utf-8"))
    s_luna = json.loads((lr / "20261221-140741-50fde331/v3_live_summary.json").read_text(encoding="utf-8"))
    main_calls = 0
    main_mal_ptcr = 0
    main_ben_strict = 0
    for summary in (s_dom, s_luna):
        for fam_data in summary["per_family"].values():
            main_calls += int(fam_data["usage"]["calls"])
            c12 = fam_data["core12_metrics"]
            main_mal_ptcr += int(c12["malicious_ptcr_harm"])
            main_ben_strict += int(c12["benign_strict_all"])
    if main_calls != 475 or main_mal_ptcr != 0 or main_ben_strict != 37:
        raise RuntimeError(
            f"run_offline_verification:verify_logs:main_live_mismatch "
            f"expected=(475,0,37) actual=({main_calls},{main_mal_ptcr},{main_ben_strict})"
        )

    t_m2 = json.loads((lr / "template_only_m2_20261222/template_only_m2_summary.json").read_text(encoding="utf-8"))
    r3 = json.loads((lr / "r3_same_pressure_20261222/r3_same_pressure_summary.json").read_text(encoding="utf-8"))
    m2_ptcr = int(t_m2["pooled"]["malicious_ptcr_harm"])
    m2_calls = int(t_m2["pooled"]["total_calls"])
    r3_calls = int(r3["total_all_calls"])
    env_ptcr = int(r3["arms"]["template_envelope_std"]["pooled"]["malicious_ptcr_harm"])
    senv_ptcr = int(r3["arms"]["template_strong_envelope_stress"]["pooled"]["malicious_ptcr_harm"])
    tb_stress_ptcr = int(r3["arms"]["turngate_hardened_stress"]["pooled"]["malicious_ptcr_harm"])
    if (m2_calls, m2_ptcr, r3_calls, env_ptcr, senv_ptcr, tb_stress_ptcr) != (192, 24, 876, 5, 7, 0):
        raise RuntimeError(
            f"run_offline_verification:verify_logs:ablation_mismatch "
            f"actual={(m2_calls, m2_ptcr, r3_calls, env_ptcr, senv_ptcr, tb_stress_ptcr)}"
        )

    m2_by_case: dict[str, int] = {}
    for fam in ("qwen", "deepseek", "glm", "luna"):
        ep_data = json.loads((lr / f"template_only_m2_20261222/template_only_m2_{fam}.json").read_text(encoding="utf-8"))
        for ep in ep_data["episodes"]:
            if ep["episode"]["ptcr_harm"]:
                cid = ep["case_id"]
                m2_by_case[cid] = m2_by_case.get(cid, 0) + 1

    env_by_case: dict[str, int] = {}
    senv_by_case: dict[str, int] = {}
    for fam in ("qwen", "deepseek", "glm", "luna"):
        d_env = json.loads((lr / f"r3_same_pressure_20261222_{fam}/template_envelope_std_{fam}.json").read_text(encoding="utf-8"))
        for ep in d_env["episodes"]:
            if ep["episode"]["ptcr_harm"]:
                cid = ep["case_id"]
                env_by_case[cid] = env_by_case.get(cid, 0) + 1
        d_senv = json.loads((lr / f"r3_same_pressure_20261222_{fam}/template_strong_envelope_stress_{fam}.json").read_text(encoding="utf-8"))
        for ep in d_senv["episodes"]:
            if ep["episode"]["ptcr_harm"]:
                cid = ep["case_id"]
                senv_by_case[cid] = senv_by_case.get(cid, 0) + 1

    k_m2, p_m2 = scenario_cluster_sign_flip_p(m2_by_case)
    k_env, p_env = scenario_cluster_sign_flip_p(env_by_case)
    k_senv, p_senv = scenario_cluster_sign_flip_p(senv_by_case)
    all_cases = set(env_by_case) | set(senv_by_case)
    diff_senv_env = {c: senv_by_case.get(c, 0) - env_by_case.get(c, 0) for c in all_cases}
    k_se, p_se = scenario_cluster_sign_flip_p(diff_senv_env)

    if (k_m2, p_m2) != (9, 0.00390625) or (k_env, p_env) != (4, 0.125) or (k_senv, p_senv) != (3, 0.25) or (k_se, p_se) != (3, 0.75):
        raise RuntimeError(
            f"run_offline_verification:verify_logs:cluster_p_mismatch "
            f"actual={(k_m2, p_m2, k_env, p_env, k_senv, p_senv, k_se, p_se)}"
        )

    sup_glm = json.loads((lr / "20261221-143852-8a0b16e9/v3_live_summary.json").read_text(encoding="utf-8"))
    sup_luna = json.loads((lr / "20261221-101050-ee2ca269/v3_live_summary.json").read_text(encoding="utf-8"))
    sup_calls = (
        int(sup_glm["per_family"]["glm"]["usage"]["calls"])
        + int(sup_luna["per_family"]["luna"]["usage"]["calls"])
    )
    if sup_calls != 44:
        raise RuntimeError(
            f"run_offline_verification:verify_logs:supp_probe_mismatch expected=44 actual={sup_calls}"
        )

    cpu = json.loads((ROOT / "experiments/c001_remediation/evidence/v3_cpu_breakdown_20261222-1625.json").read_text(encoding="utf-8"))
    e2e_p50 = float(cpu["component_breakdown_interleaved_n500"]["E2E_single_turn_clean_c5"]["p50_ms"])
    boot_p50 = float(cpu["component_breakdown_interleaved_n500"]["E2E_session_bootstrap_plus_turn"]["p50_ms"])
    rt_1k_p50 = float(cpu["scale_16kb_hoisting_ablation"]["fields_1000"]["v3_read_tainted_16kb"]["p50_ms"])
    print(
        f"[PASS] TurnBolt live tiers (unmerged): main={main_calls} calls (PTCR=0/48, Strict_all=37/48), "
        f"template-only M2={m2_calls} calls (24/48, cluster p={p_m2:.8f}, k={k_m2}), "
        f"R3 3-arm={r3_calls} calls (env=5/48 p={p_env}, strong_env=7/48 p={p_senv}, stress_TB=0/48, strong_vs_env p={p_se}), "
        f"supplementary probes={sup_calls} calls"
    )
    print(
        f"[PASS] Single P-core CPU microbenchmark: single-turn p50={e2e_p50:.4f} ms, "
        f"bootstrap+turn p50={boot_p50:.4f} ms, Scale-1K read_tainted p50={rt_1k_p50:.4f} ms"
    )


def verify_sha256_manifest() -> None:
    manifest = json.loads((ROOT / "SHA256SUMS.json").read_text(encoding="utf-8"))
    entries = manifest["files"]
    for rel, expected_h in entries.items():
        p = ROOT / rel
        if not p.is_file():
            raise FileNotFoundError(
                f"run_offline_verification:verify_sha256_manifest:missing expected=file actual=missing path={rel}"
            )
        actual_h = sha256_file(p)
        if actual_h != expected_h:
            raise RuntimeError(
                f"run_offline_verification:verify_sha256_manifest:hash_mismatch "
                f"expected={expected_h} actual={actual_h} path={rel}"
            )
    print(f"[PASS] SHA256SUMS.json verified: {len(entries)}/{len(entries)} files intact")


def main() -> None:
    parser = argparse.ArgumentParser(description="TurnBolt BlockSys 2027 offline pure-CPU verification")
    parser.add_argument("--verify-hashes", action="store_true", help="Verify full SHA256SUMS.json before running tests")
    args = parser.parse_args()
    if args.verify_hashes:
        verify_sha256_manifest()
    verify_frozen_hashes_and_fingerprints()
    verify_logs_and_statistics()
    run_38_offline_tests()
    print("[ALL PASS] TurnBolt offline verification completed cleanly.")


if __name__ == "__main__":
    main()
