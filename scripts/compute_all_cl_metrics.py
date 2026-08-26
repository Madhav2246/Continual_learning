import json
import glob
import numpy as np
from pathlib import Path

logs_root = Path(r"D:\Paper\Continual Learning\continual_learning\outputs\logs")

def get_la_and_fwt(metrics_file, num_classes_per_task=10):
    with open(metrics_file, 'r') as f:
        data = json.load(f)
    
    # data is a list of steps 0..N-1
    # step i has 'task_acc': list of length N
    N = len(data)
    
    # Learning Accuracy (LA): mean of diagonal R_{i,i}
    diag_accs = []
    for i in range(N):
        step_data = data[i]['task_acc']
        diag_accs.append(step_data[i])
    la = np.mean(diag_accs)
    
    # Forward Transfer (FWT): mean of R_{j-1, j} - b_j for j = 1..N-1 (1-indexed j=2..N)
    # b_j is random guess = 100.0 / num_classes_per_task
    b_j = 100.0 / num_classes_per_task
    fwt_list = []
    for j in range(1, N):
        # R_{j-1, j} is step j-1, task j
        zero_shot_acc = data[j-1]['task_acc'][j]
        fwt_list.append(zero_shot_acc - b_j)
    fwt = np.mean(fwt_list) if len(fwt_list) > 0 else 0.0
    
    return la, fwt

methods = ['er', 'derpp', 'ours_no_feat', 'ours_no_ewc', 'ours']

print("=== COMPUTING LA & FWT ACROSS 5 SEEDS ON CIFAR-100 ===")
for m in methods:
    la_seeds = []
    fwt_seeds = []
    for s in range(1, 6):
        # find matching folder
        if m == 'er':
            pattern = f"cifar_er_seed{s}_*"
        elif m == 'derpp':
            pattern = f"cifar_derpp_seed{s}_*"
        elif m == 'ours_no_feat':
            pattern = f"cifar_ours_no_feat_seed{s}_*"
        elif m == 'ours_no_ewc':
            pattern = f"cifar_ours_no_ewc_seed{s}_*"
        elif m == 'ours':
            pattern = f"cifar_ours_seed{s}_*"
        
        folders = list(logs_root.glob(pattern))
        # Filter for ablation folders if exist
        ablation_folders = [f for f in folders if 'ablation' in f.name]
        target_folder = ablation_folders[0] if ablation_folders else (folders[0] if folders else None)
        
        if target_folder and (target_folder / "metrics.json").exists():
            la, fwt = get_la_and_fwt(target_folder / "metrics.json", num_classes_per_task=10)
            la_seeds.append(la)
            fwt_seeds.append(fwt)
        else:
            print(f"Missing log for {m} seed {s}")
            
    if la_seeds:
        print(f"[{m:12s}] LA = {np.mean(la_seeds):.2f}% +/- {np.std(la_seeds):.2f}% | FWT = {np.mean(fwt_seeds):.2f}% +/- {np.std(fwt_seeds):.2f}%")
