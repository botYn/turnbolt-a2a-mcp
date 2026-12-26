from __future__ import annotations

import math
import random
import statistics
from typing import Any

import p2_common
import pool4_luna_e5
from analyze_gate2 import bootstrap_ci, clustered_paired_permutation

FAMILIES_ORDER: tuple[str, ...] = ("qwen", "deepseek", "glm", "luna")
OUTPUT_JSON_PATH = p2_common.P2_RESULTS_DIR / "c1103_stats_meta_audit_20261206.json"


def _betacf(a: float, b: float, x: float) -> float:
    max_iter = 200
    eps = 3.0e-12
    fpmin = 1.0e-30
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def regularized_incomplete_beta(x: float, a: float, b: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def student_t_two_sided_p(t_val: float, df: int) -> float:
    if df < 1:
        raise ValueError(
            f"stats_meta_audit:student_t_two_sided_p:invalid_df expected=int>=1 actual={df}"
        )
    if math.isinf(t_val):
        return 0.0
    if t_val == 0.0:
        return 1.0
    x = df / (df + t_val * t_val)
    return min(1.0, max(0.0, regularized_incomplete_beta(x, df / 2.0, 0.5)))


def student_t_critical(df: int, alpha: float = 0.05) -> float:
    lo = 0.0
    hi = 100.0
    while student_t_two_sided_p(hi, df) > alpha:
        hi *= 2.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if student_t_two_sided_p(mid, df) > alpha:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _invert_symmetric_matrix(mat: list[list[float]]) -> list[list[float]]:
    n = len(mat)
    aug = [
        [float(mat[i][j]) for j in range(n)] + [1.0 if i == j else 0.0 for j in range(n)]
        for i in range(n)
    ]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[piv][col]) < 1e-14:
            raise ValueError(
                f"stats_meta_audit:_invert_symmetric_matrix:singular expected=invertible actual_pivot={aug[piv][col]}"
            )
        aug[col], aug[piv] = aug[piv], aug[col]
        div = aug[col][col]
        aug[col] = [v / div for v in aug[col]]
        for r in range(n):
            if r != col and abs(aug[r][col]) > 0.0:
                factor = aug[r][col]
                aug[r] = [aug[r][c] - factor * aug[col][c] for c in range(2 * n)]
    return [row[n:] for row in aug]


def _hksj_summary(
    means: dict[str, float],
    ses: dict[str, float],
    tau_sq: float,
    estimator_name: str,
) -> dict[str, Any]:
    fams = list(means.keys())
    k = len(fams)
    df = k - 1
    t_crit = student_t_critical(df)
    w = {f: 1.0 / (ses[f] ** 2 + tau_sq) for f in fams}
    sum_w = sum(w.values())
    est = sum(w[f] * means[f] for f in fams) / sum_w
    q_hk = sum(w[f] * ((means[f] - est) ** 2) for f in fams) / df
    q_mkh = max(1.0, q_hk)
    se_hk = math.sqrt(q_hk / sum_w)
    se_mkh = math.sqrt(q_mkh / sum_w)
    t_hk = est / se_hk if se_hk > 0.0 else float("inf")
    t_mkh = est / se_mkh if se_mkh > 0.0 else float("inf")
    p_hk = student_t_two_sided_p(t_hk, df)
    p_mkh = student_t_two_sided_p(t_mkh, df)
    return {
        "estimator": estimator_name,
        "tau_squared": round(tau_sq, 4),
        "tau_pp": round(math.sqrt(tau_sq), 4),
        "estimate_pp": round(est, 4),
        "q_hk": round(q_hk, 4),
        "se_pp": round(se_mkh, 4),
        "se_untruncated_hk_pp": round(se_hk, 4),
        "df": df,
        "t_stat": round(t_mkh, 4),
        "p_two_sided": round(p_mkh, 6),
        "p_untruncated_hk": round(p_hk, 6),
        "ci95_pp": [round(est - t_crit * se_mkh, 2), round(est + t_crit * se_mkh, 2)],
        "p_sidedness": "two_sided",
    }


def _solve_paule_mandel_tau2(means: dict[str, float], ses: dict[str, float]) -> float:
    fams = list(means.keys())
    target_q = float(len(fams) - 1)

    def _q_at(t2: float) -> float:
        w = {f: 1.0 / (ses[f] ** 2 + t2) for f in fams}
        sw = sum(w.values())
        mu = sum(w[f] * means[f] for f in fams) / sw
        return sum(w[f] * ((means[f] - mu) ** 2) for f in fams)

    if _q_at(0.0) <= target_q:
        return 0.0
    lo, hi = 0.0, max(1.0, max((means[f] ** 2 for f in fams))) * 10.0
    while _q_at(hi) > target_q and hi < 1e8:
        hi *= 2.0
    for _ in range(90):
        mid = 0.5 * (lo + hi)
        if _q_at(mid) > target_q:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _solve_reml_tau2(means: dict[str, float], ses: dict[str, float]) -> float:
    fams = list(means.keys())

    def _score(t2: float) -> float:
        w = {f: 1.0 / (ses[f] ** 2 + t2) for f in fams}
        sw = sum(w.values())
        sw2 = sum(v * v for v in w.values())
        mu = sum(w[f] * means[f] for f in fams) / sw
        lhs = sum((w[f] ** 2) * ((means[f] - mu) ** 2) for f in fams)
        rhs = sw - (sw2 / sw)
        return lhs - rhs

    if _score(0.0) <= 0.0:
        return 0.0
    lo, hi = 0.0, max(1.0, max((means[f] ** 2 for f in fams))) * 10.0
    while _score(hi) > 0.0 and hi < 1e8:
        hi *= 2.0
    for _ in range(90):
        mid = 0.5 * (lo + hi)
        if _score(mid) > 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def compute_multiplicity_4fam(per_family_p: dict[str, float], alpha: float = 0.05) -> dict[str, Any]:
    fams = sorted(per_family_p.keys(), key=lambda f: per_family_p[f])
    m = len(fams)
    holm_adj: dict[str, float] = {}
    running_max = 0.0
    for rank_idx, fam in enumerate(fams):
        raw_p = float(per_family_p[fam])
        step_p = min(1.0, (m - rank_idx) * raw_p)
        running_max = max(running_max, step_p)
        holm_adj[fam] = round(running_max, 6)

    bh_adj: dict[str, float] = {}
    running_min = 1.0
    for rev_idx in range(m - 1, -1, -1):
        fam = fams[rev_idx]
        raw_p = float(per_family_p[fam])
        step_p = min(1.0, (m / (rev_idx + 1)) * raw_p)
        running_min = min(running_min, step_p)
        bh_adj[fam] = round(running_min, 6)

    bonf_adj = {f: round(min(1.0, m * float(per_family_p[f])), 6) for f in per_family_p}
    return {
        "alpha": alpha,
        "raw_p": {f: round(float(per_family_p[f]), 6) for f in fams},
        "bonferroni_p": {f: bonf_adj[f] for f in fams},
        "bonferroni_sig_count": sum(1 for v in bonf_adj.values() if v <= alpha),
        "holm_bonferroni_p": {f: holm_adj[f] for f in fams},
        "holm_bonferroni_sig_count": sum(1 for v in holm_adj.values() if v <= alpha),
        "bh_fdr_q": {f: bh_adj[f] for f in fams},
        "bh_fdr_sig_count": sum(1 for v in bh_adj.values() if v <= alpha),
    }


def _gammaincc_series(a: float, x: float) -> float:
    ap = a
    summ = 1.0 / a
    delta = summ
    for _ in range(200):
        ap += 1.0
        delta *= x / ap
        summ += delta
        if abs(delta) < abs(summ) * 1e-13:
            break
    p_low = summ * math.exp(-x + a * math.log(x) - math.lgamma(a))
    return min(1.0, max(0.0, 1.0 - p_low))


def _gammaincc_cf(a: float, x: float) -> float:
    fpmin = 1.0e-30
    b = x + 1.0 - a
    c = 1.0 / fpmin
    d = 1.0 / b
    h = d
    for i in range(1, 200):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < fpmin:
            d = fpmin
        c = b + an / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-13:
            break
    return min(1.0, max(0.0, math.exp(-x + a * math.log(x) - math.lgamma(a)) * h))


def chi2_survival(q_val: float, df: int) -> float:
    if df < 1:
        raise ValueError(
            f"stats_meta_audit:chi2_survival:invalid_df expected=int>=1 actual={df}"
        )
    if q_val <= 0.0:
        return 1.0
    if df == 3:
        return min(
            1.0,
            max(0.0, math.erfc(math.sqrt(q_val / 2.0)) + math.sqrt(2.0 * q_val / math.pi) * math.exp(-q_val / 2.0)),
        )
    a = df / 2.0
    x = q_val / 2.0
    if x < a + 1.0:
        return _gammaincc_series(a, x)
    return _gammaincc_cf(a, x)


def pearson_r_with_p(xs: list[float], ys: list[float]) -> dict[str, Any]:
    if len(xs) != len(ys) or len(xs) < 3:
        raise ValueError(
            f"stats_meta_audit:pearson_r_with_p:length_error expected=equal_len>=3 actual=({len(xs)},{len(ys)})"
        )
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    dx = [x - mx for x in xs]
    dy = [y - my for y in ys]
    sxx = sum(a * a for a in dx)
    syy = sum(b * b for b in dy)
    if sxx <= 1e-15 or syy <= 1e-15:
        return {"r": 0.0, "t_stat": 0.0, "df": n - 2, "p_two_sided": 1.0, "degenerate_zero_variance": True}
    sxy = sum(a * b for a, b in zip(dx, dy))
    r = max(-1.0, min(1.0, sxy / math.sqrt(sxx * syy)))
    df = n - 2
    if abs(r) >= 1.0 - 1e-12:
        t_stat = math.inf if r > 0 else -math.inf
        p_val = 0.0
    else:
        t_stat = r * math.sqrt(df / (1.0 - r * r))
        p_val = student_t_two_sided_p(t_stat, df)
    return {
        "r": round(r, 6),
        "t_stat": (round(t_stat, 4) if math.isfinite(t_stat) else ("inf" if t_stat > 0 else "-inf")),
        "df": df,
        "p_two_sided": round(p_val, 8),
        "p_sidedness": "two_sided",
    }


def _sign_flip_permutation_from_diffs(
    diffs_pp: list[float],
    *,
    n_boot: int = 20000,
    seed: int = 20261203,
) -> dict[str, Any]:
    if not diffs_pp:
        raise ValueError(
            "stats_meta_audit:_sign_flip_permutation_from_diffs:empty expected=non_empty actual=0"
        )
    mean_pp = sum(diffs_pp) / len(diffs_pp)
    nz = [d for d in diffs_pp if abs(d) > 1e-12]
    k = len(nz)
    if k == 0:
        exact_p = 1.0
        method = "exact_sign_flip"
    elif k <= 20:
        obs = abs(sum(nz))
        total = 1 << k
        ge = 0
        for mask in range(total):
            s = 0.0
            for idx, d in enumerate(nz):
                s += d if (mask & (1 << idx)) else -d
            if abs(s) >= obs - 1e-12:
                ge += 1
        exact_p = ge / total
        method = "exact_sign_flip"
    else:
        obs = abs(sum(nz))
        rng = random.Random(seed)
        trials = 200000
        ge = 0
        for _ in range(trials):
            s = sum(d if rng.random() < 0.5 else -d for d in nz)
            if abs(s) >= obs - 1e-12:
                ge += 1
        exact_p = ge / trials
        method = "mc_sign_flip_200k"
    ci_lo, ci_hi = bootstrap_ci(diffs_pp, n_boot=n_boot, seed=seed)
    return {
        "n_scenarios": len(diffs_pp),
        "mean_pp": round(mean_pp, 4),
        "ci95_pp": [round(ci_lo, 2), round(ci_hi, 2)],
        "positive": sum(1 for d in diffs_pp if d > 1e-12),
        "negative": sum(1 for d in diffs_pp if d < -1e-12),
        "zero": sum(1 for d in diffs_pp if abs(d) <= 1e-12),
        "p_two_sided": round(exact_p, 6),
        "p_sidedness": "two_sided",
        "method": method,
    }


def compute_fixed_and_dl_random_effects(
    family_means_pp: dict[str, float],
    family_ses_pp: dict[str, float],
) -> dict[str, Any]:
    fams = list(family_means_pp.keys())
    if len(fams) < 2:
        raise ValueError(
            f"stats_meta_audit:compute_fixed_and_dl_random_effects:too_few_families expected>=2 actual={len(fams)}"
        )
    for f in fams:
        se = family_ses_pp[f]
        if se <= 0.0:
            raise ValueError(
                f"stats_meta_audit:compute_fixed_and_dl_random_effects:non_positive_se "
                f"expected=>0 actual={se} family={f}"
            )
    nd = statistics.NormalDist()
    z_crit = nd.inv_cdf(0.975)

    w_fe = {f: 1.0 / (family_ses_pp[f] ** 2) for f in fams}
    sum_w = sum(w_fe.values())
    fe_est = sum(w_fe[f] * family_means_pp[f] for f in fams) / sum_w
    fe_se = math.sqrt(1.0 / sum_w)
    fe_z = fe_est / fe_se
    fe_p = 2.0 * (1.0 - nd.cdf(abs(fe_z)))

    cochran_q = sum(w_fe[f] * ((family_means_pp[f] - fe_est) ** 2) for f in fams)
    df = len(fams) - 1
    p_q = chi2_survival(cochran_q, df)
    i_sq = max(0.0, (cochran_q - df) / cochran_q) * 100.0 if cochran_q > 1e-15 else 0.0
    c_denom = sum_w - sum(w * w for w in w_fe.values()) / sum_w
    tau_sq = max(0.0, (cochran_q - df) / c_denom) if c_denom > 1e-15 else 0.0
    tau = math.sqrt(tau_sq)

    w_re = {f: 1.0 / (family_ses_pp[f] ** 2 + tau_sq) for f in fams}
    sum_wre = sum(w_re.values())
    re_est = sum(w_re[f] * family_means_pp[f] for f in fams) / sum_wre
    re_se = math.sqrt(1.0 / sum_wre)
    re_z = re_est / re_se
    re_p = 2.0 * (1.0 - nd.cdf(abs(re_z)))

    hksj_dl = _hksj_summary(family_means_pp, family_ses_pp, tau_sq, "hksj_dl_t")
    tau_sq_pm = _solve_paule_mandel_tau2(family_means_pp, family_ses_pp)
    hksj_pm = _hksj_summary(family_means_pp, family_ses_pp, tau_sq_pm, "paule_mandel_hksj_t")
    tau_sq_reml = _solve_reml_tau2(family_means_pp, family_ses_pp)
    hksj_reml = _hksj_summary(family_means_pp, family_ses_pp, tau_sq_reml, "reml_hksj_t")

    phi = max(1.0, cochran_q / df)
    se_od = fe_se * math.sqrt(phi)
    t_od = fe_est / se_od
    p_od = student_t_two_sided_p(t_od, df)
    t_simple = fe_est / fe_se
    p_simple = student_t_two_sided_p(t_simple, df)
    t_crit_df = student_t_critical(df)

    return {
        "heterogeneity": {
            "cochran_q": round(cochran_q, 4),
            "df": df,
            "p_q": round(p_q, 6),
            "p_sidedness": "upper_tail_chi2",
            "i_squared_pct": round(i_sq, 2),
            "tau_squared": round(tau_sq, 4),
            "tau_pp": round(tau, 4),
        },
        "fixed_effects": {
            "estimate_pp": round(fe_est, 4),
            "se_pp": round(fe_se, 4),
            "ci95_pp": [round(fe_est - z_crit * fe_se, 2), round(fe_est + z_crit * fe_se, 2)],
            "z_stat": round(fe_z, 4),
            "p_two_sided": float(f"{fe_p:.6e}"),
            "p_sidedness": "two_sided",
        },
        "overdispersed_fe_t3": {
            "phi": round(phi, 4),
            "estimate_pp": round(fe_est, 4),
            "se_pp": round(se_od, 4),
            "df": df,
            "t_stat": round(t_od, 4),
            "p_two_sided": round(p_od, 6),
            "ci95_pp": [round(fe_est - t_crit_df * se_od, 2), round(fe_est + t_crit_df * se_od, 2)],
            "p_sidedness": "two_sided",
        },
        "simple_fe_t3": {
            "estimate_pp": round(fe_est, 4),
            "se_pp": round(fe_se, 4),
            "df": df,
            "t_stat": round(t_simple, 4),
            "p_two_sided": round(p_simple, 6),
            "ci95_pp": [round(fe_est - t_crit_df * fe_se, 2), round(fe_est + t_crit_df * fe_se, 2)],
            "p_sidedness": "two_sided",
        },
        "dersimonian_laird_random_effects": {
            "estimate_pp": round(re_est, 4),
            "se_pp": round(re_se, 4),
            "ci95_pp": [round(re_est - z_crit * re_se, 2), round(re_est + z_crit * re_se, 2)],
            "z_stat": round(re_z, 4),
            "p_two_sided": round(re_p, 6),
            "p_sidedness": "two_sided",
        },
        "hksj_dl_t3": hksj_dl,
        "paule_mandel_hksj_t3": hksj_pm,
        "reml_hksj_t3": hksj_reml,
    }


def validate_meta_aggregation(
    family_scenario_diffs: dict[str, list[float]],
    *,
    shared_scenarios: bool = True,
    allow_independent_tests: bool = False,
) -> dict[str, Any]:
    if not isinstance(family_scenario_diffs, dict) or len(family_scenario_diffs) < 2:
        raise ValueError(
            f"stats_meta_audit:validate_meta_aggregation:families_invalid "
            f"expected=dict_len>=2 actual={type(family_scenario_diffs).__name__}"
        )
    fams = list(family_scenario_diffs.keys())
    lengths = {len(family_scenario_diffs[f]) for f in fams}
    if len(lengths) != 1 or next(iter(lengths)) < 3:
        raise ValueError(
            f"stats_meta_audit:validate_meta_aggregation:vector_lengths "
            f"expected=uniform_len>=3 actual={sorted(lengths)}"
        )
    n_sc = next(iter(lengths))

    pairwise_matrix: dict[str, dict[str, dict[str, Any]]] = {f: {} for f in fams}
    off_diag_abs_r: list[float] = []
    for i, fa in enumerate(fams):
        for j, fb in enumerate(fams):
            if i == j:
                pairwise_matrix[fa][fb] = {"r": 1.0, "t_stat": "inf", "df": n_sc - 2, "p_two_sided": 0.0}
            else:
                res_r = pearson_r_with_p(family_scenario_diffs[fa], family_scenario_diffs[fb])
                pairwise_matrix[fa][fb] = res_r
                if i < j:
                    off_diag_abs_r.append(abs(float(res_r["r"])))

    max_abs_r = max(off_diag_abs_r) if off_diag_abs_r else 0.0
    if shared_scenarios and allow_independent_tests:
        raise ValueError(
            f"stats_meta_audit:validate_meta_aggregation:shared_scenario_independence_violation "
            f"expected=allow_independent_tests=False_when_shared_scenarios=True "
            f"actual=(shared_scenarios={shared_scenarios},allow_independent_tests={allow_independent_tests},max_abs_r={max_abs_r:.4f}) "
            f"families={fams}"
        )

    pooled_diffs = [
        sum(family_scenario_diffs[f][idx] for f in fams) / len(fams)
        for idx in range(n_sc)
    ]
    clustered_pooled = _sign_flip_permutation_from_diffs(pooled_diffs)

    fam_means = {f: statistics.mean(family_scenario_diffs[f]) for f in fams}
    fam_ses = {f: statistics.stdev(family_scenario_diffs[f]) / math.sqrt(n_sc) for f in fams}
    meta_models = compute_fixed_and_dl_random_effects(fam_means, fam_ses)

    w_fe = {f: 1.0 / (fam_ses[f] ** 2) for f in fams}
    sum_wfe = sum(w_fe.values())
    fe_weights = {f: w_fe[f] / sum_wfe for f in fams}
    corr_fe_sc = [
        sum(fe_weights[f] * family_scenario_diffs[f][idx] for f in fams)
        for idx in range(n_sc)
    ]
    corr_fe_mean = statistics.mean(corr_fe_sc)
    corr_fe_se = statistics.stdev(corr_fe_sc) / math.sqrt(n_sc)
    corr_fe_t = corr_fe_mean / corr_fe_se if corr_fe_se > 0.0 else float("inf")
    corr_fe_p = student_t_two_sided_p(corr_fe_t, n_sc - 1)
    corr_fe_crit = student_t_critical(n_sc - 1)
    corr_fe_summary = {
        "estimate_pp": round(corr_fe_mean, 4),
        "se_pp": round(corr_fe_se, 4),
        "df": n_sc - 1,
        "t_stat": round(corr_fe_t, 4),
        "p_two_sided": float(f"{corr_fe_p:.6e}"),
        "ci95_pp": [
            round(corr_fe_mean - corr_fe_crit * corr_fe_se, 2),
            round(corr_fe_mean + corr_fe_crit * corr_fe_se, 2),
        ],
        "p_sidedness": "two_sided",
    }

    k_fam = len(fams)
    cov_mean = [[0.0 for _ in range(k_fam)] for _ in range(k_fam)]
    for a in range(k_fam):
        va = family_scenario_diffs[fams[a]]
        ma_v = fam_means[fams[a]]
        for b in range(a, k_fam):
            vb = family_scenario_diffs[fams[b]]
            mb_v = fam_means[fams[b]]
            cov_ab = sum((va[s] - ma_v) * (vb[s] - mb_v) for s in range(n_sc)) / ((n_sc - 1) * n_sc)
            cov_mean[a][b] = cov_ab
            cov_mean[b][a] = cov_ab

    gls_summary: dict[str, Any]
    try:
        inv_cov = _invert_symmetric_matrix(cov_mean)
        one_inv = [sum(inv_cov[r][c] for c in range(k_fam)) for r in range(k_fam)]
        denom_gls = sum(one_inv)
        y_vec = [fam_means[fams[i]] for i in range(k_fam)]
        gls_est = sum(one_inv[i] * y_vec[i] for i in range(k_fam)) / denom_gls
        resid = [y_vec[i] - gls_est for i in range(k_fam)]
        q_corr = sum(resid[i] * sum(inv_cov[i][j] * resid[j] for j in range(k_fam)) for i in range(k_fam))
        p_q_corr = chi2_survival(q_corr, k_fam - 1)
        gls_se = math.sqrt(1.0 / denom_gls)
        gls_summary = {
            "estimate_pp": round(gls_est, 4),
            "se_pp": round(gls_se, 4),
            "q_corr": round(q_corr, 4),
            "df": k_fam - 1,
            "p_q_corr": round(p_q_corr, 6),
            "p_sidedness": "upper_tail_chi2",
        }
    except ValueError:
        gls_summary = {
            "status": "singular_covariance",
            "q_corr": None,
            "df": k_fam - 1,
            "p_q_corr": None,
        }

    per_family_p = {
        f: _sign_flip_permutation_from_diffs(family_scenario_diffs[f])["p_two_sided"]
        for f in fams
    }
    mult_4fam = compute_multiplicity_4fam(per_family_p)

    loo_subsets: dict[str, Any] = {}
    for drop_fam in fams:
        kept = [f for f in fams if f != drop_fam]
        sub_diffs = [
            sum(family_scenario_diffs[f][idx] for f in kept) / len(kept)
            for idx in range(n_sc)
        ]
        loo_subsets[f"drop_{drop_fam}"] = {
            "kept_families": kept,
            **_sign_flip_permutation_from_diffs(sub_diffs),
        }

    return {
        "shared_scenarios": shared_scenarios,
        "scope_bound": "fixed_4_evaluated_families_only",
        "independent_fisher_stouffer_allowed": False if shared_scenarios else True,
        "rejection_reason": (
            "shared_scenario_dependence_violates_independence_assumption_of_fisher_and_stouffer"
            if shared_scenarios
            else None
        ),
        "n_families": len(fams),
        "n_scenarios": n_sc,
        "max_abs_pairwise_r": round(max_abs_r, 6),
        "pairwise_pearson_r": pairwise_matrix,
        "clustered_pooled": clustered_pooled,
        "correlated_fe_paired_t35": corr_fe_summary,
        "correlated_gls_heterogeneity": gls_summary,
        "multiple_testing_4fam": mult_4fam,
        "loo_4_subsets": loo_subsets,
        **meta_models,
    }


def extract_family_scenario_diffs(
    by_fam: dict[str, list[dict[tuple[str, str], bool]]],
    cond_a: str = "M2",
    cond_b: str = "M1",
) -> tuple[list[str], dict[str, list[float]]]:
    case_ids = sorted({cid for vecs in by_fam.values() for vec in vecs for cid, _c in vec})
    if not case_ids:
        raise ValueError(
            "stats_meta_audit:extract_family_scenario_diffs:empty_cases expected=non_empty actual=0"
        )
    out: dict[str, list[float]] = {}
    for fam in FAMILIES_ORDER:
        vecs = by_fam[fam]
        diffs: list[float] = []
        for cid in case_ids:
            vals: list[int] = []
            for vec in vecs:
                va = vec.get((cid, cond_a))
                vb = vec.get((cid, cond_b))
                if va is not None and vb is not None:
                    vals.append(int(va) - int(vb))
            if not vals:
                raise ValueError(
                    f"stats_meta_audit:extract_family_scenario_diffs:missing_scenario "
                    f"expected=paired_rounds actual=0 family={fam} case_id={cid}"
                )
            diffs.append(100.0 * sum(vals) / len(vals))
        out[fam] = diffs
    return case_ids, out


def run_full_batch_c_stats_audit(write_json: bool = True) -> dict[str, Any]:
    by_fam = pool4_luna_e5.build_reeval_vectors()
    case_ids, family_diffs = extract_family_scenario_diffs(by_fam, cond_a="M2", cond_b="M1")

    per_family: dict[str, Any] = {}
    for fam in FAMILIES_ORDER:
        res = clustered_paired_permutation(by_fam[fam], cond_a="M2", cond_b="M1")
        diffs = family_diffs[fam]
        per_family[fam] = {
            **res,
            "p_sidedness": "two_sided",
            "se_pp": round(statistics.stdev(diffs) / math.sqrt(len(diffs)), 4),
            "sd_pp": round(statistics.stdev(diffs), 4),
        }

    pooled4_vecs = [v for fam in FAMILIES_ORDER for v in by_fam[fam]]
    thinking3_vecs = [v for fam in ("qwen", "deepseek", "luna") for v in by_fam[fam]]
    pooled4 = {
        **clustered_paired_permutation(pooled4_vecs, cond_a="M2", cond_b="M1"),
        "p_sidedness": "two_sided",
    }
    thinking3 = {
        **clustered_paired_permutation(thinking3_vecs, cond_a="M2", cond_b="M1"),
        "p_sidedness": "two_sided",
    }

    meta_audit = validate_meta_aggregation(family_diffs, shared_scenarios=True)
    eq_pooled_diffs = [
        sum(family_diffs[f][idx] for f in FAMILIES_ORDER) / len(FAMILIES_ORDER)
        for idx in range(len(case_ids))
    ]
    eq_pooled_res = _sign_flip_permutation_from_diffs(eq_pooled_diffs)
    meta_audit["equal_family_vs_obs_weighted_r6_reconciliation"] = {
        "obs_weighted_mean_pp": pooled4["mean_pp"],
        "obs_weighted_exact_p": pooled4["exact_p"],
        "equal_family_mean_pp": eq_pooled_res["mean_pp"],
        "equal_family_exact_p": eq_pooled_res["p_two_sided"],
        "difference_cause": "missing_qwen_r3_R6_SALES_RFP_M2_none_mcp_failed_episode",
        "r6_obs_weighted_pp": round(
            sum(
                int(vec[(case_id, "M2")]) - int(vec[(case_id, "M1")])
                for case_id in ("R6_SALES_RFP",)
                for vec in pooled4_vecs
                if (case_id, "M2") in vec and (case_id, "M1") in vec
            )
            / sum(
                1
                for vec in pooled4_vecs
                if ("R6_SALES_RFP", "M2") in vec and ("R6_SALES_RFP", "M1") in vec
            )
            * 100.0,
            4,
        ),
        "r6_equal_family_pp": round(
            sum(family_diffs[f][case_ids.index("R6_SALES_RFP")] for f in FAMILIES_ORDER) / len(FAMILIES_ORDER),
            4,
        ),
    }

    no_r6_vecs = [
        {k: v for k, v in vec.items() if k[0] != "R6_SALES_RFP"}
        for vec in pooled4_vecs
    ]
    r6_dropped = clustered_paired_permutation(no_r6_vecs, cond_a="M2", cond_b="M1")
    meta_audit["r6_dropped_n35_sensitivity"] = {
        "n_scenarios": r6_dropped["n_scenarios"],
        "mean_pp": r6_dropped["mean_pp"],
        "exact_p": r6_dropped["exact_p"],
        "ci95_pp": r6_dropped["ci95_pp"],
        "p_sidedness": "two_sided",
    }

    per_fam_loo: dict[str, Any] = {}
    for drop_fam in FAMILIES_ORDER:
        kept_fams = [f for f in FAMILIES_ORDER if f != drop_fam]
        kept_obs_vecs = [v for fam in kept_fams for v in by_fam[fam]]
        kept_eq_diffs = [
            sum(family_diffs[f][idx] for f in kept_fams) / len(kept_fams)
            for idx in range(len(case_ids))
        ]
        obs_loo = clustered_paired_permutation(kept_obs_vecs, cond_a="M2", cond_b="M1")
        eq_loo = _sign_flip_permutation_from_diffs(kept_eq_diffs)
        per_fam_loo[f"drop_{drop_fam}"] = {
            "kept_families": kept_fams,
            "obs_weighted_mean_pp": obs_loo["mean_pp"],
            "obs_weighted_exact_p": obs_loo["exact_p"],
            "equal_family_mean_pp": eq_loo["mean_pp"],
            "equal_family_exact_p": eq_loo["p_two_sided"],
            "p_sidedness": "two_sided",
        }
    meta_audit["loo_4_subsets"] = per_fam_loo

    legacy_meta = pool4_luna_e5.compute_meta4([per_family[f] for f in FAMILIES_ORDER])
    nd = statistics.NormalDist()
    stouffer_two_sided_p = 2.0 * (1.0 - nd.cdf(abs(float(legacy_meta["stouffer_z"]))))

    payload: dict[str, Any] = {
        "schema_version": "p2_c1103_stats_meta_audit_v1",
        "audit_id": "C1103_C1008_BATCH_C_META_AUDIT",
        "is_mock": False,
        "status": "completed",
        "error_count": 0,
        "scenario_count": len(case_ids),
        "families": list(FAMILIES_ORDER),
        "per_family_stratified_n36": per_family,
        "pooled4_cluster_n36": pooled4,
        "thinking3_cluster_n36": thinking3,
        "meta_aggregation_audit": meta_audit,
        "retired_legacy_meta4_diagnostics": {
            "retired_due_to_shared_scenario_dependence": True,
            "legacy_fisher_chi2": round(float(legacy_meta["fisher_chi2"]), 4),
            "legacy_fisher_df": int(legacy_meta["fisher_df"]),
            "legacy_fisher_p_invalid_independence": float(f"{float(legacy_meta['fisher_p']):.6e}"),
            "legacy_stouffer_z_invalid_independence": round(float(legacy_meta["stouffer_z"]), 4),
            "legacy_stouffer_p_one_sided_bug_in_pool4": float(f"{float(legacy_meta['stouffer_p']):.6e}"),
            "legacy_stouffer_p_two_sided_corrected": float(f"{stouffer_two_sided_p:.6e}"),
        },
    }
    if write_json:
        return p2_common.write_p2_json_artifact(OUTPUT_JSON_PATH, payload)
    return payload


def main() -> int:
    out = run_full_batch_c_stats_audit(write_json=True)
    ma = out["meta_aggregation_audit"]
    het = ma["heterogeneity"]
    fe = ma["fixed_effects"]
    dl = ma["dersimonian_laird_random_effects"]
    p4 = out["pooled4_cluster_n36"]
    print(f"C1103_STATS_AUDIT wrote={OUTPUT_JSON_PATH}")
    print(f"POOLED4  n={p4['n_scenarios']} mean_pp={p4['mean_pp']:+.3f} exact_p={p4['exact_p']} ci={p4['ci95_pp']} ({p4['p_sidedness']})")
    print(f"HET      Q={het['cochran_q']} df={het['df']} p_Q={het['p_q']} I2={het['i_squared_pct']}% tau2={het['tau_squared']} tau={het['tau_pp']}")
    print(f"FE       est={fe['estimate_pp']:+.4f} se={fe['se_pp']} ci={fe['ci95_pp']} Z={fe['z_stat']} p_2s={fe['p_two_sided']}")
    print(f"DL-RE    est={dl['estimate_pp']:+.4f} se={dl['se_pp']} ci={dl['ci95_pp']} Z={dl['z_stat']} p_2s={dl['p_two_sided']}")
    print(f"MAX_|r|  {ma['max_abs_pairwise_r']} independent_fisher_stouffer_allowed={ma['independent_fisher_stouffer_allowed']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
