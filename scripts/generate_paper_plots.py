import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl

# Configure publication-grade Springer LNNS plot style
mpl.rcParams['font.family'] = 'serif'
mpl.rcParams['font.serif'] = ['DejaVu Serif', 'Times New Roman', 'Computer Modern Roman']
mpl.rcParams['axes.labelsize'] = 10
mpl.rcParams['axes.titlesize'] = 11
mpl.rcParams['xtick.labelsize'] = 9
mpl.rcParams['ytick.labelsize'] = 9
mpl.rcParams['legend.fontsize'] = 9
mpl.rcParams['figure.titlesize'] = 12

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOG_ROOT = PROJECT_ROOT / "outputs" / "logs"
FIGURES_ROOT = PROJECT_ROOT / "figures"

METHODS = ["er", "derpp", "ours"]
SEEDS = [1, 2, 3, 4, 5]
METHOD_LABELS = {
    "er": "ER (Baseline)",
    "derpp": "DER++ (Buzzega et al.)",
    "ours": "Ours (FAKD Full)"
}
COLORS = {
    "er": "#d62728",      # Academic Red
    "derpp": "#ff7f0e",   # Academic Orange
    "ours": "#1f77b4"     # Academic Blue
}
MARKERS = {
    "er": "s",
    "derpp": "^",
    "ours": "o"
}

def load_metrics(method: str, seed: int):
    path = LOG_ROOT / f"cifar_{method}_seed{seed}_ablation" / "metrics.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing metrics file: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def get_accuracy_matrix(metrics_data):
    matrix = np.zeros((10, 10))
    for step_data in metrics_data:
        step = step_data["step"]
        accs = step_data["task_acc"]
        matrix[step] = accs
    return matrix

def get_average_accuracy_curve(matrix):
    curve = []
    for i in range(10):
        avg = np.mean(matrix[i, :i+1])
        curve.append(avg)
    return np.array(curve)

def generate_accuracy_curve(all_curves):
    fig, ax = plt.subplots(figsize=(6.5, 4.2), dpi=300)
    
    tasks = np.arange(1, 11)
    for method in METHODS:
        curves = np.stack(all_curves[method], axis=0)  # shape: (5, 10)
        mean_curve = curves.mean(axis=0)
        std_curve = curves.std(axis=0, ddof=1)
        
        ax.plot(
            tasks, mean_curve,
            label=METHOD_LABELS[method],
            color=COLORS[method],
            linewidth=2.0,
            marker=MARKERS[method],
            markersize=5,
            markeredgewidth=0.5,
            markeredgecolor='white'
        )
        ax.fill_between(
            tasks, mean_curve - std_curve, mean_curve + std_curve,
            color=COLORS[method], alpha=0.15
        )
        
    ax.set_xlabel("Incremental Task Index ($t$)", fontweight='bold')
    ax.set_ylabel("Average Incremental Accuracy (\%)", fontweight='bold')
    ax.set_title("Split-CIFAR-100: Average Incremental Accuracy Comparison", fontweight='bold', pad=10)
    ax.set_xticks(tasks)
    ax.set_xlim(0.8, 10.2)
    ax.set_ylim(0, 100)
    ax.grid(True, linestyle=":", alpha=0.6)
    
    ax.legend(frameon=True, facecolor="white", edgecolor="gray", shadow=False, loc="upper right")
    plt.tight_layout()
    
    curve_path = FIGURES_ROOT / "cifar_ablation_accuracy_curve.png"
    plt.savefig(curve_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[Plot] Saved Springer-style Accuracy Curve: {curve_path}")

def generate_heatmaps(all_matrices):
    for method in ["ours", "derpp"]:
        matrices = np.stack(all_matrices[method], axis=0)  # shape: (5, 10, 10)
        mean_matrix = matrices.mean(axis=0)               # shape: (10, 10)
        
        fig, ax = plt.subplots(figsize=(6.8, 5.8), dpi=300)
        cmap = "Blues" if method == "ours" else "Oranges"
        im = ax.imshow(mean_matrix, cmap=cmap, vmin=0, vmax=100, aspect='equal')
        
        ax.set_xlabel("Evaluated Task Index ($j$)", fontweight='bold')
        ax.set_ylabel("Training Step Task Index ($i$)", fontweight='bold')
        
        method_title = "FAKD Framework (Ours Full)" if method == "ours" else "DER++ Baseline (Buzzega et al.)"
        ax.set_title(f"Accuracy Matrix $R_{{i,j}}$: {method_title}", fontweight='bold', pad=10)
        
        ax.set_xticks(np.arange(10))
        ax.set_yticks(np.arange(10))
        ax.set_xticklabels(np.arange(1, 11))
        ax.set_yticklabels(np.arange(1, 11))
        
        for i in range(10):
            for j in range(i + 1):
                val = mean_matrix[i, j]
                text_color = "white" if val > 55 else "black"
                ax.text(j, i, f"{val:.1f}", ha="center", va="center", color=text_color, fontsize=7.5, fontweight='bold')
                
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.ax.tick_params(labelsize=8)
        cbar.set_label("Test Accuracy (\%)", fontweight='bold', fontsize=9)
        
        plt.tight_layout()
        matrix_path = FIGURES_ROOT / f"cifar_{method}_matrix_current.png"
        plt.savefig(matrix_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"[Plot] Saved Springer-style Heatmap: {matrix_path}")

def main():
    FIGURES_ROOT.mkdir(exist_ok=True)
    
    all_curves = {m: [] for m in METHODS}
    all_matrices = {m: [] for m in METHODS}
    
    for method in METHODS:
        for seed in SEEDS:
            metrics_data = load_metrics(method, seed)
            matrix = get_accuracy_matrix(metrics_data)
            curve = get_average_accuracy_curve(matrix)
            all_curves[method].append(curve)
            all_matrices[method].append(matrix)
            
    generate_accuracy_curve(all_curves)
    generate_heatmaps(all_matrices)

if __name__ == "__main__":
    main()
