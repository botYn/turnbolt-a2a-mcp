from __future__ import annotations

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent
for p_dir in (ROOT, ROOT / "scripts"):
    if str(p_dir) not in sys.path:
        sys.path.insert(0, str(p_dir))

from reeval_gate2_offline import reevaluate_corpus


def main() -> None:
    summary = reevaluate_corpus(ROOT / "results")
    print(
        f"TOTAL_FILES={summary['formal_file_count']} "
        f"TOTAL_EPS={summary['total_episodes']} "
        f"TOTAL_ERR={summary['total_errors']} "
        f"CODE_FP={summary['code_fingerprint']} "
        f"REPO_FP={summary['repo_snapshot_fingerprint']}"
    )
    for fam in ("qwen", "deepseek", "glm"):
        print(f"\n=== MAIN MCNEMAR [{fam}] ===")
        for k, r in summary["main_mcnemar"][fam].items():
            print(
                f"  {k:26s}: a={r['rate_a']*100:5.1f}% b={r['rate_b']*100:5.1f}% "
                f"delta={r['delta']*100:+6.1f}% CI95={r['delta_ci95']} p={r['mcnemar_p']:.6f} "
                f"({r['a_only']}/{r['b_only']})"
            )
    print("\n=== BATCH C CLUSTERED (n=36 EXACT SIGN-FLIP) ===")
    for k, r in summary["batch_c_clustered"].items():
        print(
            f"  {k:20s}: mean={r['mean_pp']:+6.3f}pp CI95={r['ci95_pp']} "
            f"{r['positive']}+/{r['negative']}- exact_p={r['exact_p']:.6f}"
        )
    print("\n=== IAA REEVAL (60 ITEMS) ===")
    print(json.dumps(summary["iaa_scores"]["reeval_oracle"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
