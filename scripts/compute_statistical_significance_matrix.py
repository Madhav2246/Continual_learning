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

def cohens_d(x: np.ndarray, y: np.ndarray) -> float:
    nx, ny = x.size, y.size
    var_x = x.var(ddof=1)
    var_y = y.var(ddof=1)
    pooled = np.sqrt(((nx - 1) * var_x + (ny - 1) * var_y) / (nx + ny - 2))
    return 0.0 if pooled == 0 else float((x.mean() - y.mean()) / pooled)

def main():
    ANALYSIS_ROOT.mkdir(exist_ok=True)
    
    aa_data = {}
    bwt_data = {}
    
    for method in METHODS:
        summaries = load_summary(method)
        aa_data[method] = np.array([s["final_avg_accuracy"] for s in summaries], dtype=np.float64)
        bwt_data[method] = np.array([s["backward_transfer"] for s in summaries], dtype=np.float64)
        
    p_matrix = {}
    t_matrix = {}
    d_matrix = {}
    
    for m1 in METHODS:
        p_matrix[m1] = {}
        t_matrix[m1] = {}
        d_matrix[m1] = {}
        for m2 in METHODS:
            if m1 == m2:
                p_matrix[m1][m2] = 1.0
                t_matrix[m1][m2] = 0.0
                d_matrix[m1][m2] = 0.0
            else:
                res = stats.ttest_rel(aa_data[m1], aa_data[m2])
                p_matrix[m1][m2] = float(res.pvalue)
                t_matrix[m1][m2] = float(res.statistic)
                d_matrix[m1][m2] = cohens_d(aa_data[m1], aa_data[m2])

    full_report = {
        "p_values_matrix": p_matrix,
        "t_statistics_matrix": t_matrix,
        "cohens_d_matrix": d_matrix,
        "descriptive_statistics": {
            m: {
                "aa_mean": float(aa_data[m].mean()),
                "aa_std": float(aa_data[m].std(ddof=1)),
                "bwt_mean": float(bwt_data[m].mean()),
                "bwt_std": float(bwt_data[m].std(ddof=1)),
            }
            for m in METHODS
        }
    }
    
    out_file = ANALYSIS_ROOT / "full_statistical_significance_matrix.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(full_report, f, indent=2)
        
    print("=== STATISTICAL SIGNIFICANCE MATRIX (Paired t-tests & Cohen's d) ===")
    print(f"{'Method 1':<15} vs {'Method 2':<15} | {'t-stat':<10} | {'p-value':<12} | {'Cohen d':<10}")
    print("-" * 65)
    for m1 in METHODS:
        for m2 in METHODS:
            if m1 != m2:
                print(f"{m1:<15} vs {m2:<15} | {t_matrix[m1][m2]:<10.3f} | {p_matrix[m1][m2]:<12.4e} | {d_matrix[m1][m2]:<10.3f}")

if __name__ == "__main__":
    main()
