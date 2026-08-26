import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOG_ROOT = PROJECT_ROOT / "outputs" / "logs"
ANALYSIS_ROOT = PROJECT_ROOT / "analysis_outputs"
METHODS = ["er", "derpp", "ours_no_feat", "ours_no_ewc", "ours"]
SEEDS = [1, 2, 3, 4, 5]


def load_summary(method: str) -> list[dict]:
    values = []
    for seed in SEEDS:
        path = LOG_ROOT / f"cifar_{method}_seed{seed}_ablation" / "summary.json"
        if not path.exists():
            raise FileNotFoundError(f"Missing summary: {path}")
        with open(path, "r", encoding="utf-8") as handle:
            values.append(json.load(handle))
    return values


def mean_std(values: list[float]) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    return float(arr.mean()), float(arr.std(ddof=1)) if arr.size > 1 else 0.0


def paired_pvalue(x: np.ndarray, y: np.ndarray) -> float:
    return float(stats.ttest_rel(x, y).pvalue)


def cohens_d(x: np.ndarray, y: np.ndarray) -> float:
    nx = x.size
    ny = y.size
    var_x = x.var(ddof=1)
    var_y = y.var(ddof=1)
    pooled = np.sqrt(((nx - 1) * var_x + (ny - 1) * var_y) / (nx + ny - 2))
    return 0.0 if pooled == 0 else float((x.mean() - y.mean()) / pooled)


def main() -> None:
    ANALYSIS_ROOT.mkdir(exist_ok=True)

    rows = []
    aa_by_method = {}
    bwt_by_method = {}

    for method in METHODS:
        summaries = load_summary(method)
        aa = np.asarray([item["final_avg_accuracy"] for item in summaries], dtype=np.float64)
        bwt = np.asarray([item["backward_transfer"] for item in summaries], dtype=np.float64)
        aa_mean, aa_std = mean_std(aa.tolist())
        bwt_mean, bwt_std = mean_std(bwt.tolist())
        aa_by_method[method] = aa
        bwt_by_method[method] = bwt
        rows.append({
            "Method": method,
            "AA_mean": aa_mean,
            "AA_std": aa_std,
            "BWT_mean": bwt_mean,
            "BWT_std": bwt_std,
        })

    derpp_aa = aa_by_method["derpp"]
    pvalues = {}
    for method in ("ours_no_feat", "ours_no_ewc", "ours"):
        pvalues[method] = paired_pvalue(aa_by_method[method], derpp_aa)

    rows = [
        {
            **row,
            "p_value_vs_DER++": pvalues.get(row["Method"], "") if row["Method"] in pvalues else "",
        }
        for row in rows
    ]

    df = pd.DataFrame(rows)
    df.to_csv(ANALYSIS_ROOT / "component_ablation_results.csv", index=False)
    with open(ANALYSIS_ROOT / "component_ablation_results.json", "w", encoding="utf-8") as handle:
        json.dump({
            "methods": rows,
            "p_values_vs_derpp": pvalues,
            "cohens_d_ours_vs_derpp": cohens_d(aa_by_method["ours"], derpp_aa),
        }, handle, indent=2)

    print("COMPONENT ABLATION FINAL RESULTS")
    print("Method              AA mean ± std        BWT mean ± std       p vs DER++")
    for row in rows:
        p_val = row["p_value_vs_DER++"]
        p_str = f"{p_val:.4g}" if isinstance(p_val, float) else "-"
        print(
            f"{row['Method']:<18} {row['AA_mean']:.2f} ± {row['AA_std']:.2f}      "
            f"{row['BWT_mean']:.2f} ± {row['BWT_std']:.2f}      {p_str}"
        )
    print(f"\nCohen's d (Ours vs DER++): {cohens_d(aa_by_method['ours'], derpp_aa):.4f}")


if __name__ == "__main__":
    main()
