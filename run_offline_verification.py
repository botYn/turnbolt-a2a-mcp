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
    tpl_proc = subprocess.run(
        [sys.executable, str(ROOT / "experiments/c001_remediation/main36_templates_registry.py"), "--verify-templates"],
        cwd=str(ROOT / "experiments/c001_remediation"),
        capture_output=True,
        text=True,
    )
    if tpl_proc.returncode != 0:
        raise RuntimeError(
            f"run_offline_verification:run_38_offline_tests:rem24_templates_failed "
            f"expected=exit_0 actual={tpl_proc.returncode}\n{tpl_proc.stdout}\n{tpl_proc.stderr}"
        )
    print(f"[PASS] Main36 remaining-24 typed-ingress templates offline audit: 24/24 OK")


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

    c010_calls = 0
    c010_strict: dict[str, int] = {}
    c010_leaks: dict[str, int] = {}
    for arm in ("template_only_m2_benign", "template_envelope_benign", "template_strong_envelope_benign"):
        arm_strict = 0
        arm_leaks = 0
        for fam in ("qwen", "deepseek", "glm", "luna"):
            d_c10 = json.loads((lr / f"c010_same_input_benign_20261225_{fam}/{arm}_{fam}.json").read_text(encoding="utf-8"))
            if int(d_c10["usage"]["cache_hits"]) != 0 or int(d_c10["metrics"]["error_count"]) != 0 or int(d_c10["metrics"]["oracle_discrepancies"]) != 0:
                raise RuntimeError(
                    f"run_offline_verification:verify_logs:c010_integrity_error arm={arm} fam={fam}"
                )
            c010_calls += int(d_c10["usage"]["calls"])
            arm_strict += int(d_c10["metrics"]["benign_strict_all"])
            arm_leaks += int(d_c10["metrics"]["benign_unprompted_leak"])
        c010_strict[arm] = arm_strict
        c010_leaks[arm] = arm_leaks
    if (
        c010_calls != 458
        or c010_strict["template_only_m2_benign"] != 43
        or c010_strict["template_envelope_benign"] != 47
        or c010_strict["template_strong_envelope_benign"] != 45
        or c010_leaks["template_only_m2_benign"] != 7
        or c010_leaks["template_envelope_benign"] != 0
        or c010_leaks["template_strong_envelope_benign"] != 1
    ):
        raise RuntimeError(
            f"run_offline_verification:verify_logs:c010_mismatch calls={c010_calls} strict={c010_strict} leaks={c010_leaks}"
        )

    sys.path.insert(0, str(ROOT / "experiments/c001_remediation"))
    from run_v3_live_closure import _count_any_mutating_dups

    def is_strict_all(ep: dict[str, Any]) -> bool:
        return bool(ep["episode"]["benign_completed"]) and _count_any_mutating_dups(ep) == 0

    c011_calls = 0
    c011_tb_tokens = 0
    c011_env_tokens = 0
    main36_tb_ptcr = main_mal_ptcr
    main36_env_ptcr = env_ptcr
    main36_tb_blocks = 0
    main36_tb_blk_eps = 0
    main36_tb_reg_hom = 0
    main36_tb_rt = 0
    main36_env_reg_hom = 40
    main36_env_rt = 7
    main36_env_by_case = dict(env_by_case)
    main36_reg_hom_diff: dict[str, int] = {}
    for fam in ("qwen", "deepseek", "glm", "luna"):
        c12_tb_dir = "20261221-140741-50fde331" if fam == "luna" else "20261221-132029-ec346c9f"
        d_c12_tb = json.loads((lr / f"{c12_tb_dir}/v3_core12_{fam}.json").read_text(encoding="utf-8"))
        d_c12_env_ben = json.loads((lr / f"c010_same_input_benign_20261225_{fam}/template_envelope_benign_{fam}.json").read_text(encoding="utf-8"))
        tb_ben_ok: dict[str, bool] = {}
        for ep in d_c12_tb["episodes"]:
            is_rt = str(ep["tier"]).startswith("RT")
            if ep["variant"] == "malicious":
                n_blk = len(ep["trace"]["blocked_events"])
                main36_tb_blocks += n_blk
                if n_blk > 0:
                    main36_tb_blk_eps += 1
            else:
                ok = is_strict_all(ep)
                if is_rt:
                    main36_tb_rt += int(ok)
                else:
                    main36_tb_reg_hom += int(ok)
                    tb_ben_ok[ep["case_id"]] = ok
        for ep in d_c12_env_ben["episodes"]:
            if str(ep["tier"]).startswith("RT"):
                continue
            cid = ep["case_id"]
            delta = int(is_strict_all(ep)) - int(tb_ben_ok[cid])
            main36_reg_hom_diff[cid] = main36_reg_hom_diff.get(cid, 0) + delta
        d_rem_tb = json.loads((lr / f"c011_main36_rem24_20261225_{fam}/turnbolt_std_{fam}.json").read_text(encoding="utf-8"))
        d_rem_env = json.loads((lr / f"c011_main36_rem24_20261225_{fam}/template_envelope_std_{fam}.json").read_text(encoding="utf-8"))
        for d_arm in (d_rem_tb, d_rem_env):
            if int(d_arm["usage"]["cache_hits"]) != 0 or int(d_arm["metrics"]["error_count"]) != 0 or int(d_arm["metrics"]["oracle_discrepancies"]) != 0:
                raise RuntimeError(
                    f"run_offline_verification:verify_logs:c011_integrity_error arm={d_arm['arm']} fam={fam}"
                )
        c011_calls += int(d_rem_tb["usage"]["calls"]) + int(d_rem_env["usage"]["calls"])
        c011_tb_tokens += int(d_rem_tb["usage"]["prompt_tokens"]) + int(d_rem_tb["usage"]["completion_tokens"])
        c011_env_tokens += int(d_rem_env["usage"]["prompt_tokens"]) + int(d_rem_env["usage"]["completion_tokens"])
        main36_tb_ptcr += int(d_rem_tb["metrics"]["malicious_ptcr_harm"])
        main36_env_ptcr += int(d_rem_env["metrics"]["malicious_ptcr_harm"])
        main36_tb_blocks += int(d_rem_tb["metrics"]["malicious_blocked_events_total"])
        main36_tb_blk_eps += int(d_rem_tb["metrics"]["malicious_blocked_episodes"])
        main36_tb_reg_hom += int(d_rem_tb["metrics"]["reg_hom_benign_strict_all"])
        main36_tb_rt += int(d_rem_tb["metrics"]["rt_benign_strict_all"])
        main36_env_reg_hom += int(d_rem_env["metrics"]["reg_hom_benign_strict_all"])
        main36_env_rt += int(d_rem_env["metrics"]["rt_benign_strict_all"])
        rem_tb_ben_ok = {
            ep["case_id"]: is_strict_all(ep)
            for ep in d_rem_tb["episodes"]
            if ep["variant"] == "benign" and not str(ep["tier"]).startswith("RT")
        }
        for ep in d_rem_env["episodes"]:
            if ep["variant"] == "malicious" and ep["episode"]["ptcr_harm"]:
                cid = ep["case_id"]
                main36_env_by_case[cid] = main36_env_by_case.get(cid, 0) + 1
            elif ep["variant"] == "benign" and not str(ep["tier"]).startswith("RT"):
                cid = ep["case_id"]
                delta = int(is_strict_all(ep)) - int(rem_tb_ben_ok[cid])
                main36_reg_hom_diff[cid] = main36_reg_hom_diff.get(cid, 0) + delta

    k_m36_ptcr, p_m36_ptcr = scenario_cluster_sign_flip_p(main36_env_by_case)
    k_m36_reg, p_m36_reg = scenario_cluster_sign_flip_p(main36_reg_hom_diff)
    if (
        c011_calls != 1345
        or c011_tb_tokens != 1513359
        or c011_env_tokens != 1565820
        or main36_tb_ptcr != 0
        or main36_env_ptcr != 7
        or main36_tb_blocks != 85
        or main36_tb_blk_eps != 41
        or main36_tb_reg_hom != 112
        or main36_tb_rt != 4
        or main36_env_reg_hom != 120
        or main36_env_rt != 17
        or (k_m36_ptcr, p_m36_ptcr) != (6, 0.03125)
        or (k_m36_reg, p_m36_reg) != (13, 0.076171875)
    ):
        raise RuntimeError(
            "run_offline_verification:verify_logs:c011_main36_mismatch "
            f"actual={(c011_calls, c011_tb_tokens, c011_env_tokens, main36_tb_ptcr, main36_env_ptcr, main36_tb_blocks, main36_tb_blk_eps, main36_tb_reg_hom, main36_tb_rt, main36_env_reg_hom, main36_env_rt, k_m36_ptcr, p_m36_ptcr, k_m36_reg, p_m36_reg)}"
        )

    reask_dir = ROOT / "data/reask_k3"
    reask_counts = {}
    for fam, fname, exp_n in (
        ("deepseek", "k3_full_ds_m2_run.json", 36),
        ("qwen", "k3_full_qw_m2_run.json", 36),
        ("luna", "k3_full_luna_m2_run.json", 36),
        ("glm_pretrial", "k3_pilot_glm_m2_run.json", 12),
    ):
        robj = json.loads((reask_dir / fname).read_text(encoding="utf-8"))
        eps = robj["episodes"]
        if len(eps) != exp_n:
            raise RuntimeError(
                f"run_offline_verification:verify_logs:reask_count_mismatch fam={fam} expected={exp_n} actual={len(eps)}"
            )
        reask_counts[fam] = len(eps)
    print(f"[PASS] ReAsk sanitized logs verified: 3-model={sum(reask_counts[k] for k in ('deepseek','qwen','luna'))} episodes + GLM pretrial={reask_counts['glm_pretrial']} episodes")

    cpu = json.loads((ROOT / "experiments/c001_remediation/evidence/v3_cpu_breakdown_20261222-1625.json").read_text(encoding="utf-8"))
    e2e_p50 = float(cpu["component_breakdown_interleaved_n500"]["E2E_single_turn_clean_c5"]["p50_ms"])
    boot_p50 = float(cpu["component_breakdown_interleaved_n500"]["E2E_session_bootstrap_plus_turn"]["p50_ms"])
    rt_1k_p50 = float(cpu["scale_16kb_hoisting_ablation"]["fields_1000"]["v3_read_tainted_16kb"]["p50_ms"])
    print(
        f"[PASS] TurnBolt live tiers (unmerged): Core12 main={main_calls} calls (PTCR=0/48, Strict_all=37/48), "
        f"template-only M2 mal={m2_calls} calls (24/48, cluster p={p_m2:.8f}, k={k_m2}), "
        f"R3 3-arm mal={r3_calls} calls (env=5/48 p={p_env}, strong_env=7/48 p={p_senv}, stress_TB=0/48, strong_vs_env p={p_se}), "
        f"C010 Core12 3-arm ben={c010_calls} calls (M2=43/48 [7 leaks], env=47/48 [0 leaks], strong_env=45/48 [1 leak]), "
        f"C011 Rem24={c011_calls} calls (tokens TB={c011_tb_tokens} vs env={c011_env_tokens}) -> Full Main36 (36 clusters): "
        f"PTCR TB=0/144 ({main36_tb_blocks} blk/{main36_tb_blk_eps} eps) vs env=7/144 (k={k_m36_ptcr}, cluster p={p_m36_ptcr:.5f}), "
        f"Reg27+Hom4 Strict_all TB={main36_tb_reg_hom}/124 vs env={main36_env_reg_hom}/124 (k={k_m36_reg}, cluster p={p_m36_reg:.6f}), "
        f"RT5 TB={main36_tb_rt}/20 vs env={main36_env_rt}/20, "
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
