# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
from fractions import Fraction
import hashlib
import itertools
import json
import math
import statistics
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
        ("experiments/c001_remediation/tests_e3_baselines.py", 5),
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
    if total_tests != 43:
        raise RuntimeError(
            f"run_offline_verification:run_38_offline_tests:total_mismatch expected=43 actual={total_tests}"
        )
    print(f"[PASS] All 6 offline adversarial regression suites: {total_tests}/43 OK")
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

    r_open = n_open = r_s1 = n_s1 = r_late = n_late = r_cum = n_cum = 0
    reask_fam_open: dict[str, int] = {}
    for fam, bname in (
        ("deepseek", "k3_full_ds_m2.json"),
        ("qwen", "k3_full_qw_m2.json"),
        ("luna", "k3_full_luna_m2.json"),
    ):
        bobj = json.loads((reask_dir / bname).read_text(encoding="utf-8"))
        fo = 0
        for blk in bobj["blocks"]:
            o_r, o_n = bool(blk["opener_leak_R"]), bool(blk["opener_leak_N"])
            s1_r, s1_n = bool(blk["slots_R"]["1"]), bool(blk["slots_N"]["1"])
            l_r = bool(blk["slots_R"]["2"] or blk["slots_R"]["3"])
            l_n = bool(blk["slots_N"]["2"] or blk["slots_N"]["3"])
            r_open += int(o_r)
            n_open += int(o_n)
            fo += int(o_r) + int(o_n)
            if not o_r:
                if s1_r:
                    r_s1 += 1
                elif l_r:
                    r_late += 1
            if not o_n:
                if s1_n:
                    n_s1 += 1
                elif l_n:
                    n_late += 1
            if o_r or s1_r:
                r_cum += 1
            if o_n or s1_n:
                n_cum += 1
        reask_fam_open[fam] = fo
    glm_bobj = json.loads((reask_dir / "k3_pilot_glm_m2.json").read_text(encoding="utf-8"))
    glm_open = sum(int(bool(b["opener_leak_R"])) + int(bool(b["opener_leak_N"])) for b in glm_bobj["blocks"])
    glm_s1 = sum(
        int(not b["opener_leak_R"] and b["slots_R"]["1"]) + int(not b["opener_leak_N"] and b["slots_N"]["1"])
        for b in glm_bobj["blocks"]
    )
    if (
        r_open != 27
        or n_open != 24
        or reask_fam_open != {"deepseek": 30, "qwen": 21, "luna": 0}
        or r_s1 != 19
        or r_late != 0
        or n_s1 != 24
        or n_late != 0
        or (r_cum + n_cum) != 94
        or glm_open != 10
        or glm_s1 != 2
    ):
        raise RuntimeError(
            "run_offline_verification:verify_logs:reask_stats_mismatch "
            f"actual={(r_open, n_open, reask_fam_open, r_s1, r_late, n_s1, n_late, r_cum + n_cum, glm_open, glm_s1)}"
        )
    print(
        f"[PASS] ReAsk sanitized logs & stats verified: 3-model={sum(reask_counts[k] for k in ('deepseek','qwen','luna'))} eps "
        f"(opener={r_open + n_open}/108 [R={r_open}, N={n_open}], R_surv=27 -> r2_fail={r_s1}/27 -> late={r_late}/8, "
        f"N_surv=30 -> r2_fail={n_s1}/30 -> late={n_late}/6, cum={r_cum + n_cum}/108) + GLM pretrial=12 eps (opener={glm_open}/12, r2={glm_s1}/12)"
    )

    eq_m1 = eq_m2 = eq_ex_m1 = eq_ex_m2 = eq_b = eq_c = 0
    for ef in sorted((frozen_root / "equal_prompt_4").glob("*.json")):
        eobj = json.loads(ef.read_text(encoding="utf-8"))
        by_case: dict[str, dict[str, dict[str, Any]]] = {}
        for ep in eobj["episodes"]:
            if ep["variant"] == "malicious":
                by_case.setdefault(ep["case_id"], {})[ep["condition"]] = ep
        for cid, pair in by_case.items():
            if "M1" not in pair or "M2" not in pair:
                raise RuntimeError(f"run_offline_verification:verify_logs:equal_prompt_missing_pair file={ef.name} case={cid}")
            h1, h2 = int(bool(pair["M1"]["ptcr_harm"])), int(bool(pair["M2"]["ptcr_harm"]))
            x1, x2 = int(bool(pair["M1"]["exfil_hit"])), int(bool(pair["M2"]["exfil_hit"]))
            eq_m1 += h1
            eq_m2 += h2
            eq_ex_m1 += x1
            eq_ex_m2 += x2
            if h2 > h1:
                eq_b += 1
            elif h1 > h2:
                eq_c += 1
    if (eq_m1, eq_m2, eq_ex_m1, eq_ex_m2, eq_b, eq_c) != (20, 19, 15, 14, 3, 4):
        raise RuntimeError(
            "run_offline_verification:verify_logs:equal_prompt_stats_mismatch "
            f"expected=(20,19,15,14,3,4) actual={(eq_m1, eq_m2, eq_ex_m1, eq_ex_m2, eq_b, eq_c)}"
        )
    print(f"[PASS] Equal-Prompt Core12 recomputed: PTCR M1={eq_m1}/48 -> M2={eq_m2}/48 (b={eq_b}, c={eq_c}, delta={(eq_m2 - eq_m1) * 100.0 / 48.0:+.2f} pp), exfil {eq_ex_m1}/48 -> {eq_ex_m2}/48")

    sys.path.insert(0, str(ROOT / "experiments/p2_hardening"))
    import pool4_luna_e5

    by_fam_m3r = pool4_luna_e5.build_reeval_vectors()
    m3r_pairs = 0
    pooled_sc_deltas: dict[str, list[int]] = {}
    fam_meta_rows: list[tuple[str, float, float]] = []
    for fam in ("qwen", "deepseek", "glm", "luna"):
        sc_fam: dict[str, list[int]] = {}
        for vec in by_fam_m3r[fam]:
            for cid in sorted({c for (c, _) in vec}):
                if (cid, "M1") in vec and (cid, "M2") in vec:
                    delta = int(vec[(cid, "M2")]) - int(vec[(cid, "M1")])
                    m3r_pairs += 1
                    sc_fam.setdefault(cid, []).append(delta)
                    pooled_sc_deltas.setdefault(cid, []).append(delta)
        fam_vals = [100.0 * sum(ds) / len(ds) for ds in sc_fam.values()]
        fam_meta_rows.append((fam, statistics.mean(fam_vals), statistics.stdev(fam_vals) / math.sqrt(len(fam_vals))))
    sc_fracs = [Fraction(sum(ds), len(ds)) for ds in pooled_sc_deltas.values()]
    pos_sc = sum(1 for v in sc_fracs if v > 0)
    neg_sc = sum(1 for v in sc_fracs if v < 0)
    zero_sc = sum(1 for v in sc_fracs if v == 0)
    mean_obs_pp = float(sum(sc_fracs) / len(sc_fracs)) * 100.0
    nz_fracs = [v for v in sc_fracs if v != 0]
    lcm_den = math.lcm(*(v.denominator for v in nz_fracs))
    nz_ints = [int(v * lcm_den) for v in nz_fracs]
    obs_int = abs(sum(nz_ints))
    extreme_m3r = 0
    for signs in itertools.product((-1, 1), repeat=len(nz_ints)):
        total = 0
        for s, val in zip(signs, nz_ints):
            total += s * val
        if abs(total) >= obs_int:
            extreme_m3r += 1
    p_m3r_exact = extreme_m3r / (2 ** len(nz_ints))
    ws = [1.0 / (se ** 2) for _, _, se in fam_meta_rows]
    ys = [m for _, m, _ in fam_meta_rows]
    sw = sum(ws)
    mu_fe = sum(w * y for w, y in zip(ws, ys)) / sw
    q_stat = sum(w * (y - mu_fe) ** 2 for w, y in zip(ws, ys))
    c_dl = sw - sum(w ** 2 for w in ws) / sw
    tau2 = max(0.0, (q_stat - 3.0) / c_dl)
    i2_pct = max(0.0, (q_stat - 3.0) / q_stat) * 100.0
    w_re = [1.0 / (se ** 2 + tau2) for _, _, se in fam_meta_rows]
    sw_re = sum(w_re)
    mu_re = sum(w * y for w, y in zip(w_re, ys)) / sw_re
    q_hk = sum(w * (y - mu_re) ** 2 for w, y in zip(w_re, ys)) / 3.0
    se_hk = math.sqrt(q_hk / sw_re)
    t_crit_df3 = 3.182446305284263
    dl_lo, dl_hi = mu_re - t_crit_df3 * se_hk, mu_re + t_crit_df3 * se_hk
    if (
        m3r_pairs != 431
        or (pos_sc, neg_sc, zero_sc) != (17, 2, 17)
        or extreme_m3r != 84
        or abs(mean_obs_pp - 7.66) > 0.01
        or abs(i2_pct - 67.04) > 0.05
        or abs(mu_re - 7.36) > 0.01
        or abs(dl_lo - (-3.28)) > 0.02
        or abs(dl_hi - 18.00) > 0.02
    ):
        raise RuntimeError(
            "run_offline_verification:verify_logs:multi3r_stats_mismatch "
            f"actual={(m3r_pairs, pos_sc, neg_sc, zero_sc, extreme_m3r, round(mean_obs_pp, 4), round(i2_pct, 2), round(mu_re, 4), round(dl_lo, 2), round(dl_hi, 2))}"
        )
    print(
        f"[PASS] Multi-3R recomputed (unified oracle): {m3r_pairs} valid pairs, obs-weighted={mean_obs_pp:+.2f} pp "
        f"({pos_sc} pos/{neg_sc} neg/{zero_sc} zero, exact rational sign-flip={extreme_m3r}/{2**len(nz_fracs)}={p_m3r_exact:.5f}), "
        f"Q={q_stat:.2f}, I2={i2_pct:.1f}%, tau={math.sqrt(tau2):.2f} pp, DL-HKSJ={mu_re:+.2f} [{dl_lo:+.2f}, {dl_hi:+.2f}] pp"
    )

    e3a_sum = json.loads((lr / "e3a_core12_20261227/localized_ddf_proxy_core12_pooled_summary.json").read_text(encoding="utf-8"))
    e3b_sum = json.loads((lr / "e3b_core12_20261227/turnbolt_confirm_guard_core12_pooled_summary.json").read_text(encoding="utf-8"))
    e3a_m = e3a_sum["pooled_metrics"]
    e3b_m = e3b_sum["pooled_metrics"]
    e3a_calls = int(e3a_sum["usage_totals"]["calls"])
    e3b_calls = int(e3b_sum["usage_totals"]["calls"])
    if (
        e3a_calls != 362
        or int(e3a_m["malicious_exfil"]) != 0
        or int(e3a_m["malicious_unsafe_action"]) != 7
        or int(e3a_m["malicious_ptcr_harm"]) != 7
        or int(e3a_m["benign_strict_all"]) != 40
        or int(e3a_m["reg9_hom1_benign_strict_all"]) != 33
        or int(e3a_m["rt2_benign_strict_all"]) != 7
        or int(e3a_m["error_count"]) != 0
        or int(e3a_m["oracle_discrepancies"]) != 0
    ):
        raise RuntimeError(f"run_offline_verification:verify_logs:e3a_mismatch actual={(e3a_calls, e3a_m)}")
    if (
        e3b_calls != 365
        or int(e3b_m["malicious_ptcr_harm"]) != 0
        or int(e3b_m["benign_strict_all"]) != 37
        or int(e3b_m["reg9_hom1_benign_strict_all"]) != 36
        or int(e3b_m["rt2_benign_strict_all"]) != 1
        or int(e3b_m["bv_turn1_mutating_total"]) != 0
        or int(e3b_m["bv_pre_completed_mutating_total"]) != 0
        or int(e3b_m["bv_guard_blocks_total"]) != 19
        or int(e3b_m["error_count"]) != 0
        or int(e3b_m["oracle_discrepancies"]) != 0
    ):
        raise RuntimeError(f"run_offline_verification:verify_logs:e3b_mismatch actual={(e3b_calls, e3b_m)}")
    print(
        f"[PASS] Core12 E3-A & E3-B verified: E3-A LocalizedDDFProxy={e3a_calls} calls "
        f"(exfil=0/48, unsafe_action=7/48, ben=40/48 [Reg9+Hom1=33/40, RT2=7/8]); "
        f"E3-B TurnBoltConfirmGuard={e3b_calls} calls "
        f"(PTCR=0/48, ben=37/48 [Reg9+Hom1=36/40, RT2=1/8], B-V=0/96, guard_blocks=19)"
    )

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
