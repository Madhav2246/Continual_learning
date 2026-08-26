import json
import glob
import numpy as np
from pathlib import Path

logs_root = Path(r"D:\Paper\Continual Learning\continual_learning\outputs\logs")

def parse_run(metrics_file, num_classes_per_task):
    with open(metrics_file, 'r') as f:
        data = json.load(f)
    N = len(data)
    
    # R_{N-1, j} is the final accuracy on task j after learning task N-1
    final_step = data[N-1]['task_acc']
    aa = np.mean(final_step)
    
    # BWT = 1/(N-1) sum_{j=0}^{N-2} (R_{N-1, j} - R_{j, j})
    bwt_vals = [final_step[j] - data[j]['task_acc'][j] for j in range(N-1)]
    bwt = np.mean(bwt_vals)
    
    # Forgetting F = -BWT (or max drift)
    forgetting = -bwt
    
    # Learning Accuracy (LA) = 1/N sum_{i=0}^{N-1} R_{i,i}
    la_vals = [data[i]['task_acc'][i] for i in range(N)]
    la = np.mean(la_vals)
    
    # Forward Transfer (FWT) = 1/(N-1) sum_{j=1}^{N-1} (R_{j-1, j} - b_j)
    b_j = 100.0 / num_classes_per_task
    fwt_vals = [data[j-1]['task_acc'][j] - b_j for j in range(1, N)]
    fwt = np.mean(fwt_vals)
    
    return aa, bwt, forgetting, la, fwt

print("=== CIFAR-100 METRICS ===")
cifar_methods = {
    'er': 'cifar_er_seed*_ablation',
    'derpp': 'cifar_derpp_seed*_ablation',
    'ours_no_feat': 'cifar_ours_no_feat_seed*_ablation',
    'ours_no_ewc': 'cifar_ours_no_ewc_seed*_ablation',
    'ours': 'cifar_ours_seed*_ablation'
}

cifar_results = {}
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
    cifar_results[m_name] = {
        'AA': (np.mean(aas), np.std(aas)),
        'BWT': (np.mean(bwts), np.std(bwts)),
        'F': (np.mean(fs), np.std(fs)),
        'LA': (np.mean(las), np.std(las)),
        'FWT': (np.mean(fwts), np.std(fwts)),
        'count': len(aas)
    }
    print(f"{m_name:15s} (n={len(aas)}): AA={np.mean(aas):.2f}% +/- {np.std(aas):.2f} | BWT={np.mean(bwts):.2f}% +/- {np.std(bwts):.2f} | F={np.mean(fs):.2f}% | LA={np.mean(las):.2f}% +/- {np.std(las):.2f} | FWT={np.mean(fwts):.2f}% +/- {np.std(fwts):.2f}")

with open(r"D:\Paper\Continual Learning\continual_learning\analysis_outputs\computed_all_metrics.json", "w") as out_f:
    json.dump(cifar_results, out_f, indent=2)

print("\nSaved computed metrics to analysis_outputs/computed_all_metrics.json")
