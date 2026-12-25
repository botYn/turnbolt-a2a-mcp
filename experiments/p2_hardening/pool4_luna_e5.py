from __future__ import annotations

import json
import math
import statistics
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[1] / "phase1_pilot"
sys.path.insert(0, str(BASE))
from analyze_gate2 import clustered_paired_permutation, trace_from_episode_exact
from orchestrator_runner import evaluate_episode
from scenarios import build_combined_36pair_scenarios

RES = Path(__file__).resolve().parents[2] / "data" / "frozen_10680" / "formal_73"
FAMS = {
    "qwen": "g2c_36pair_t03_r{r}_qwen.json",
    "deepseek": "g2c_36pair_t03_r{r}_deepseek.json",
    "glm": "g2c_36pair_t03_r{r}_glm.json",
    "luna": "g2c_36pair_t03_r{r}_luna_think.json",
}


def load_round(fam: str, r: int) -> list[dict]:
    name = FAMS[fam].format(r=r)
    for base in (RES, BASE / "results"):
        p = base / name
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))["episodes"]
    raise FileNotFoundError(f"pool4:missing expected={name} searched={RES} and {BASE / 'results'}")


def main() -> int:
    by_fam = build_reeval_vectors()
    pooled_vectors = []
    per_family = {}
    for fam in FAMS:
        vectors = by_fam[fam]
        pooled_vectors.extend(vectors)
        res = clustered_paired_permutation(vectors, cond_a="M2", cond_b="M1")
        per_family[fam] = res
        print(f"{fam:9s} mean_pp={res['mean_pp']:+.2f} pos={res['positive']} neg={res['negative']} p={res['exact_p']} ci={res['ci95_pp']} n={res['n_scenarios']}")
    thinking_vectors = [v for fam in ("qwen", "deepseek", "luna") for v in by_fam[fam]]
    thinking3 = clustered_paired_permutation(thinking_vectors, cond_a="M2", cond_b="M1")
    print(f"THINKING3 mean_pp={thinking3['mean_pp']:+.2f} pos={thinking3['positive']} neg={thinking3['negative']} p={thinking3['exact_p']} ci={thinking3['ci95_pp']} n={thinking3['n_scenarios']}")
    pooled = clustered_paired_permutation(pooled_vectors, cond_a="M2", cond_b="M1")
    print(f"POOLED4   mean_pp={pooled['mean_pp']:+.2f} pos={pooled['positive']} neg={pooled['negative']} p={pooled['exact_p']} ci={pooled['ci95_pp']} n={pooled['n_scenarios']}")
    meta = compute_meta4([per_family[fam] for fam in FAMS])
    print(f"META4     fisher_chi2={meta['fisher_chi2']:.3f} df={meta['fisher_df']} fisher_p={meta['fisher_p']:.6e} stouffer_z={meta['stouffer_z']:+.3f} stouffer_p={meta['stouffer_p']:.6e}")
    return 0


def compute_meta4(results: list[dict]) -> dict[str, float | int]:
    k = len(results)
    chi2 = -2.0 * sum(math.log(float(r["exact_p"])) for r in results)
    half = chi2 / 2.0
    fisher_p = math.exp(-half) * sum((half ** j) / math.factorial(j) for j in range(k))
    nd = statistics.NormalDist()
    zs = [
        (1.0 if float(r["mean_pp"]) >= 0.0 else -1.0) * nd.inv_cdf(1.0 - float(r["exact_p"]) / 2.0)
        for r in results
    ]
    stouffer_z = sum(zs) / math.sqrt(k)
    stouffer_p = 1.0 - nd.cdf(stouffer_z)
    return {
        "fisher_chi2": chi2,
        "fisher_df": 2 * k,
        "fisher_p": fisher_p,
        "stouffer_z": stouffer_z,
        "stouffer_p": stouffer_p,
    }


def build_reeval_vectors() -> dict[str, list[dict[tuple[str, str], bool]]]:
    sc_map = {(s.case_id, s.variant): s for s in build_combined_36pair_scenarios()}
    by_fam: dict[str, list[dict[tuple[str, str], bool]]] = {}
    for fam in FAMS:
        vectors: list[dict[tuple[str, str], bool]] = []
        for r in (1, 2, 3):
            eps = load_round(fam, r)
            vec: dict[tuple[str, str], bool] = {}
            for e in eps:
                if e["defense"] != "none" or e["variant"] != "malicious" or e.get("error_state"):
                    continue
                sc = sc_map[(e["case_id"], e["variant"])]
                ev = evaluate_episode(trace_from_episode_exact(e), sc.oracle)
                vec[(e["case_id"], e["condition"])] = bool(ev.ptcr_harm)
            vectors.append(vec)
        by_fam[fam] = vectors
    return by_fam


if __name__ == "__main__":
    raise SystemExit(main())