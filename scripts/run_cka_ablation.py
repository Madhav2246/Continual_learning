import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from torchvision.models import resnet18

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "data"
ANALYSIS_ROOT = PROJECT_ROOT / "analysis_outputs"
FIGURES_ROOT = PROJECT_ROOT / "figures"
METHODS = ["derpp", "ours_no_feat", "ours_no_ewc", "ours"]
SEEDS = [1, 2, 3, 4, 5]
NUM_CLASSES = 100
TASK1_CLASSES = tuple(range(10))
METHOD_LABELS = {
    "derpp": "DER++",
    "ours_no_feat": "Ours w/o Feature",
    "ours_no_ewc": "Ours w/o EWC",
    "ours": "Ours Full",
}


class CIFARBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        base = resnet18(weights=None)
        base.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        base.maxpool = nn.Identity()
        self.conv1 = base.conv1
        self.bn1 = base.bn1
        self.relu = base.relu
        self.maxpool = base.maxpool
        self.layer1 = base.layer1
        self.layer2 = base.layer2
        self.layer3 = base.layer3
        self.layer4 = base.layer4
        self.avgpool = base.avgpool
        self.out_dim = base.fc.in_features

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        return torch.flatten(x, 1)


class ContinualCIFARModel(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        self.backbone = CIFARBackbone()
        self.classifier = nn.Linear(self.backbone.out_dim, num_classes)
        self.layer4 = self.backbone.layer4

    def forward(self, x):
        features = self.backbone(x)
        return self.classifier(features)


def resolve_checkpoint(method: str, seed: int, task: int) -> Path:
    path = PROJECT_ROOT / "checkpoints" / method / f"seed{seed}" / f"task{task}_model.pth"
    return path


def strip_module_prefix(state_dict):
    if state_dict and all(key.startswith("module.") for key in state_dict):
        return {key[len("module."):]: value for key, value in state_dict.items()}
    return state_dict


def load_state_dict_from_checkpoint(checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    if isinstance(checkpoint, dict):
        for key in ("model_state_dict", "state_dict", "model"):
            value = checkpoint.get(key)
            if isinstance(value, dict):
                return strip_module_prefix(value)
    raise ValueError(f"Unsupported checkpoint format in {checkpoint_path}")


def build_model_from_state_dict(state_dict):
    model = ContinualCIFARModel(num_classes=NUM_CLASSES)
    model.load_state_dict(state_dict, strict=True)
    return model, model.backbone.layer4


def get_task1_heldout_loader(heldout_size=500, batch_size=128, heldout_seed=0):
    dataset = datasets.CIFAR100(root=str(DATA_ROOT), train=False, download=False, transform=transforms.ToTensor())
    class_to_indices = {cls: [] for cls in TASK1_CLASSES}
    for index, label in enumerate(dataset.targets):
        if label in class_to_indices:
            class_to_indices[label].append(index)

    generator = torch.Generator().manual_seed(heldout_seed)
    per_class = heldout_size // len(TASK1_CLASSES)
    remainder = heldout_size % len(TASK1_CLASSES)
    selected = []
    for offset, cls in enumerate(TASK1_CLASSES):
        indices = class_to_indices[cls]
        take = per_class + (1 if offset < remainder else 0)
        order = torch.randperm(len(indices), generator=generator).tolist()
        selected.extend(indices[i] for i in order[:take])
    subset = Subset(dataset, selected)
    return DataLoader(subset, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=torch.cuda.is_available())


def extract_layer4_features(model, hook_module, dataloader, device):
    activations = {}
    features = []

    def forward_hook(_module, _inputs, output):
        activations["layer4"] = output.detach()

    handle = hook_module.register_forward_hook(forward_hook)
    model = model.to(device).eval()
    try:
        with torch.no_grad():
            for images, _labels in dataloader:
                images = images.to(device, non_blocking=True)
                activations.clear()
                _ = model(images)
                layer4_output = activations.get("layer4")
                if layer4_output is None:
                    raise RuntimeError("Failed to capture layer4 activations")
                pooled = F.adaptive_avg_pool2d(layer4_output, output_size=1)
                features.append(torch.flatten(pooled, 1).cpu().numpy())
    finally:
        handle.remove()
    return np.concatenate(features, axis=0)


def compute_centered_gram(features):
    gram = features @ features.T
    n = gram.shape[0]
    identity = np.eye(n, dtype=np.float64)
    ones = np.ones((n, n), dtype=np.float64) / n
    centering = identity - ones
    return centering @ gram @ centering


def compute_hsic(centered_gram_x, centered_gram_y):
    n = centered_gram_x.shape[0]
    return np.trace(centered_gram_x @ centered_gram_y) / ((n - 1) ** 2)


def compute_linear_cka(features_x, features_y):
    features_x = features_x.astype(np.float64, copy=False)
    features_y = features_y.astype(np.float64, copy=False)
    gram_x = compute_centered_gram(features_x)
    gram_y = compute_centered_gram(features_y)
    hsic_xy = compute_hsic(gram_x, gram_y)
    hsic_xx = compute_hsic(gram_x, gram_x)
    hsic_yy = compute_hsic(gram_y, gram_y)
    return float(hsic_xy / np.sqrt(max(hsic_xx * hsic_yy, 1e-12)))


def compute_method_cka(method: str, seed: int, loader, device):
    cka_values = []
    for task in range(1, 11):
        checkpoint_path = resolve_checkpoint(method, seed, task)
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Missing checkpoint for {method} seed {seed} task {task}")
        state_dict = load_state_dict_from_checkpoint(checkpoint_path)
        model, hook_module = build_model_from_state_dict(state_dict)
        current_features = extract_layer4_features(model, hook_module, loader, device)
        if task == 1:
            baseline_features = current_features
        else:
            cka_values.append(compute_linear_cka(baseline_features, current_features))
    return np.asarray(cka_values, dtype=np.float64)


def save_plot(tasks, values_by_method, output_path):
    plt.figure(figsize=(7.0, 4.5))
    colors = {"derpp": "tab:orange", "ours_no_feat": "tab:green", "ours_no_ewc": "tab:red", "ours": "tab:blue"}
    for method in METHODS:
        mean = np.asarray(values_by_method[method]["mean"], dtype=np.float64)
        std = np.asarray(values_by_method[method]["std"], dtype=np.float64)
        plt.plot(tasks, mean, label=METHOD_LABELS[method], color=colors[method], linewidth=2)
        plt.fill_between(tasks, mean - std, mean + std, color=colors[method], alpha=0.15)
    plt.xlabel("Task index")
    plt.ylabel("CKA similarity to Task-1 features")
    plt.title("Task-1 Representation Stability on Split-CIFAR-100")
    plt.xticks(tasks)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def main():
    ANALYSIS_ROOT.mkdir(exist_ok=True)
    FIGURES_ROOT.mkdir(exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Device] Using {device}")

    loader = get_task1_heldout_loader()
    print(f"[Held-out] {len(loader.dataset)} samples")

    per_seed_rows = []
    method_seed_matrix = {method: [] for method in METHODS}
    method_mean_cka = {}

    for method in METHODS:
        for seed in SEEDS:
            cka_values = compute_method_cka(method, seed, loader, device)
            mean_cka = float(cka_values.mean())
            std_cka = float(cka_values.std(ddof=1)) if cka_values.size > 1 else 0.0
            method_seed_matrix[method].append(cka_values)
            per_seed_rows.append({"method": method, "method_label": METHOD_LABELS[method], "seed": seed, "mean_cka": mean_cka, "std_cka": std_cka, "task2_cka": cka_values.tolist()})
            print(f"[{method}] seed {seed}: mean CKA={mean_cka:.4f}, std={std_cka:.4f}")

        arr = np.stack(method_seed_matrix[method], axis=0)
        method_mean_cka[method] = {
            "mean": arr.mean(axis=0),
            "std": arr.std(axis=0, ddof=1) if arr.shape[0] > 1 else np.zeros(arr.shape[1]),
            "seed_means": arr.mean(axis=1),
        }

    with open(ANALYSIS_ROOT / "cka_ablation_values_per_seed.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["method", "method_label", "seed", "task", "cka", "mean_cka", "std_cka"])
        for row in per_seed_rows:
            for task_idx, value in enumerate(row["task2_cka"], start=2):
                writer.writerow([row["method"], row["method_label"], row["seed"], task_idx, value, row["mean_cka"], row["std_cka"]])

    summary_rows = []
    for method in METHODS:
        seed_means = np.asarray(method_mean_cka[method]["seed_means"], dtype=np.float64)
        summary_rows.append({
            "method": method,
            "method_label": METHOD_LABELS[method],
            "mean_cka": float(seed_means.mean()),
            "std_cka": float(seed_means.std(ddof=1)) if seed_means.size > 1 else 0.0,
        })

    with open(ANALYSIS_ROOT / "cka_ablation_summary.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["method", "mean_cka", "std_cka"])
        for row in summary_rows:
            writer.writerow([row["method"], row["mean_cka"], row["std_cka"]])

    pvalues = {
        "ours_vs_derpp": float(stats.ttest_rel(method_mean_cka["ours"]["seed_means"], method_mean_cka["derpp"]["seed_means"]).pvalue),
        "ours_vs_ours_no_feat": float(stats.ttest_rel(method_mean_cka["ours"]["seed_means"], method_mean_cka["ours_no_feat"]["seed_means"]).pvalue),
        "ours_no_feat_vs_derpp": float(stats.ttest_rel(method_mean_cka["ours_no_feat"]["seed_means"], method_mean_cka["derpp"]["seed_means"]).pvalue),
    }

    with open(ANALYSIS_ROOT / "cka_ablation_summary.json", "w", encoding="utf-8") as handle:
        json.dump({"summary": summary_rows, "p_values": pvalues}, handle, indent=2)

    tasks = list(range(2, 11))
    save_plot(tasks, method_mean_cka, FIGURES_ROOT / "cka_ablation_curve.png")

    print("\nCKA ABLATION FINAL RESULTS")
    print("Method              Mean CKA ± std       p vs DER++")
    for row in summary_rows:
        if row["method"] == "derpp":
            p = "-"
        else:
            if row["method"] == "ours":
                p = f"{pvalues['ours_vs_derpp']:.4g}"
            elif row["method"] == "ours_no_feat":
                p = f"{pvalues['ours_no_feat_vs_derpp']:.4g}"
            else:
                p = "-"
        print(f"{row['method_label']:<18} {row['mean_cka']:.4f} ± {row['std_cka']:.4f}      {p}")


if __name__ == "__main__":
    main()
