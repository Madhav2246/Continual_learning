import json
import numpy as np
from pathlib import Path

logs_root = Path(r"D:\Paper\Continual Learning\continual_learning\outputs\logs")

def parse_run(metrics_file, num_classes_per_task):
    with open(metrics_file, 'r') as f:
        data = json.load(f)
    N = len(data)
    
    final_step = data[N-1]['task_acc']
    aa = float(np.mean(final_step))
    
    bwt_vals = [final_step[j] - data[j]['task_acc'][j] for j in range(N-1)]
    bwt = float(np.mean(bwt_vals))
    forgetting = -bwt
    
    la_vals = [data[i]['task_acc'][i] for i in range(N)]
    la = float(np.mean(la_vals))
    
    b_j = 100.0 / num_classes_per_task
    fwt_vals = [data[j-1]['task_acc'][j] - b_j for j in range(1, N)]
    fwt = float(np.mean(fwt_vals))
    
    return aa, bwt, forgetting, la, fwt

report_lines = []
report_lines.append("=== EMPIRICAL METRICS SUMMARY ACROSS 5 SEEDS ===")

cifar_methods = {
    'er': 'cifar_er_seed*_ablation',
    'derpp': 'cifar_derpp_seed*_ablation',
    'ours_no_feat': 'cifar_ours_no_feat_seed*_ablation',
    'ours_no_ewc': 'cifar_ours_no_ewc_seed*_ablation',
    'ours': 'cifar_ours_seed*_ablation'
}

for m_name, pattern in cifar_methods.items():
    folders = sorted(list(logs_root.glob(pattern)))
    aas, bwts, fs, las, fwts = [], [], [], [], []
    for f in folders:
        mf = f / "metrics.json"
        if mf.exists():
            aa, bwt, f_val, la, fwt = parse_run(mf, num_classes_per_task=10)
            aas.append(aa)
            bwts.append(bwt)
            fs.append(f_val)
            las.append(la)
            fwts.append(fwt)
    line = f"{m_name:15s} (n={len(aas)}): AA={np.mean(aas):.2f}% +/- {np.std(aas):.2f}% | BWT={np.mean(bwts):.2f}% +/- {np.std(bwts):.2f}% | F={np.mean(fs):.2f}% +/- {np.std(fs):.2f}% | LA={np.mean(las):.2f}% +/- {np.std(las):.2f}% | FWT={np.mean(fwts):.2f}% +/- {np.std(fwts):.2f}%"
    report_lines.append(line)

with open(r"D:\Paper\Continual Learning\continual_learning\analysis_outputs\computed_metrics_report.txt", "w") as out_f:
    out_f.write("\n".join(report_lines))

print("Report generated.")
