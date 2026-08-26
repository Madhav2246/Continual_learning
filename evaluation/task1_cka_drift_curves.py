import argparse
import csv
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from torchvision.models import resnet18

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


NUM_CLASSES = 100
NUM_TASKS = 10
TASK1_CLASSES = tuple(range(10))


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compute Task-1 CKA similarity and feature drift curves for continual learning."
    )
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("analysis_outputs"))
    parser.add_argument("--heldout-size", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--heldout-seed", type=int, default=0)
    parser.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    parser.add_argument(
        "--ours-pattern",
        type=str,
        default="checkpoints/ours/seed{seed}/task{task}_model.pth",
    )
    parser.add_argument(
        "--derpp-pattern",
        type=str,
        default="checkpoints/derpp/seed{seed}/task{task}_model.pth",
    )
    return parser.parse_args()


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


def set_plot_style():
    plt.rcParams.update(
        {
            "font.size": 12,
            "axes.grid": True,
            "grid.alpha": 0.3,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def resolve_checkpoint(pattern, seed, task):
    path = Path(pattern.format(seed=seed, task=task))
    if not path.is_absolute():
        path = PROJECT_ROOT / path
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

        tensor_dict = {
            key: value for key, value in checkpoint.items() if isinstance(value, torch.Tensor)
        }
        if tensor_dict:
            return strip_module_prefix(tensor_dict)

    raise ValueError(f"Unsupported checkpoint format in {checkpoint_path}")


def build_model_from_state_dict(state_dict):
    keys = set(state_dict.keys())

    if any(key.startswith("backbone.") for key in keys):
        model = ContinualCIFARModel(num_classes=NUM_CLASSES)
        model.load_state_dict(state_dict, strict=True)
        return model, model.backbone.layer4

    model = resnet18(weights=None, num_classes=NUM_CLASSES)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    model.load_state_dict(state_dict, strict=True)
    return model, model.layer4


def get_task1_heldout_loader(data_root, heldout_size, batch_size, heldout_seed):
    dataset = datasets.CIFAR100(
        root=str(data_root),
        train=False,
        download=False,
        transform=transforms.ToTensor(),
    )

    class_to_indices = {cls: [] for cls in TASK1_CLASSES}
    for index, label in enumerate(dataset.targets):
        if label in class_to_indices:
            class_to_indices[label].append(index)

    generator = torch.Generator().manual_seed(heldout_seed)
    per_class = heldout_size // len(TASK1_CLASSES)
    remainder = heldout_size % len(TASK1_CLASSES)

    selected_indices = []
    for class_offset, cls in enumerate(TASK1_CLASSES):
        indices = class_to_indices[cls]
        take = per_class + (1 if class_offset < remainder else 0)
        order = torch.randperm(len(indices), generator=generator).tolist()
        selected_indices.extend(indices[i] for i in order[:take])

    subset = Subset(dataset, selected_indices)
    return DataLoader(
        subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )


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
                    raise RuntimeError("Failed to capture layer4 activations.")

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


def compute_average_feature_drift(baseline_features, current_features):
    distances = np.linalg.norm(current_features - baseline_features, axis=1)
    return float(distances.mean())


def save_plot(tasks, ours_mean, ours_std, derpp_mean, derpp_std, ylabel, output_path):
    set_plot_style()
    plt.figure(figsize=(6.5, 4.5))

    ours_mean = np.asarray(ours_mean)
    ours_std = np.asarray(ours_std)
    derpp_mean = np.asarray(derpp_mean)
    derpp_std = np.asarray(derpp_std)

    plt.plot(tasks, ours_mean, color="tab:blue", linestyle="-", linewidth=2, label="Ours")
    plt.fill_between(tasks, ours_mean - ours_std, ours_mean + ours_std, color="tab:blue", alpha=0.2)

    plt.plot(tasks, derpp_mean, color="tab:orange", linestyle="--", linewidth=2, label="DER++")
    plt.fill_between(
        tasks,
        derpp_mean - derpp_std,
        derpp_mean + derpp_std,
        color="tab:orange",
        alpha=0.2,
    )

    plt.xlabel("Task number")
    plt.ylabel(ylabel)
    plt.xticks(tasks)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def save_summary_csv(tasks, ours_summary, derpp_summary, output_path):
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "task",
                "ours_cka_mean",
                "ours_cka_std",
                "derpp_cka_mean",
                "derpp_cka_std",
                "ours_drift_mean",
                "ours_drift_std",
                "derpp_drift_mean",
                "derpp_drift_std",
            ]
        )
        for index, task in enumerate(tasks):
            writer.writerow(
                [
                    task,
                    ours_summary["cka_mean"][index],
                    ours_summary["cka_std"][index],
                    derpp_summary["cka_mean"][index],
                    derpp_summary["cka_std"][index],
                    ours_summary["drift_mean"][index],
                    ours_summary["drift_std"][index],
                    derpp_summary["drift_mean"][index],
                    derpp_summary["drift_std"][index],
                ]
            )


def save_raw_seed_csv(tasks, ours_raw, derpp_raw, seeds, output_path):
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["seed", "task", "ours_cka", "derpp_cka", "ours_drift", "derpp_drift"])
        for seed_index, seed in enumerate(seeds):
            for task_index, task in enumerate(tasks):
                writer.writerow(
                    [
                        seed,
                        task,
                        ours_raw["cka"][seed_index, task_index],
                        derpp_raw["cka"][seed_index, task_index],
                        ours_raw["drift"][seed_index, task_index],
                        derpp_raw["drift"][seed_index, task_index],
                    ]
                )


def extract_features_across_tasks_for_seed(method_name, seed, checkpoint_pattern, dataloader, output_dir, device):
    method_feature_dir = output_dir / "features" / method_name / f"seed{seed}"
    method_feature_dir.mkdir(parents=True, exist_ok=True)

    features_by_task = {}
    for task in range(1, NUM_TASKS + 1):
        checkpoint_path = resolve_checkpoint(checkpoint_pattern, seed=seed, task=task)
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Missing checkpoint: {checkpoint_path}")

        state_dict = load_state_dict_from_checkpoint(checkpoint_path)
        model, hook_module = build_model_from_state_dict(state_dict)
        features = extract_layer4_features(model, hook_module, dataloader, device)
        expected_shape = (len(dataloader.dataset), 512)
        if features.shape != expected_shape:
            raise ValueError(f"Expected features of shape {expected_shape}, got {features.shape}")

        np.save(method_feature_dir / f"task{task}_features.npy", features)
        features_by_task[task] = features
        print(f"[{method_name}][seed {seed}] Task {task}: saved features with shape {features.shape}")

    return features_by_task


def compute_curves(features_by_task):
    baseline = features_by_task[1]
    cka_values = []
    drift_values = []

    for task in range(1, NUM_TASKS + 1):
        current = features_by_task[task]
        cka_values.append(compute_linear_cka(baseline, current))
        drift_values.append(compute_average_feature_drift(baseline, current))

    return np.asarray(cka_values, dtype=np.float64), np.asarray(drift_values, dtype=np.float64)


def compute_summary(raw_values):
    return {
        "cka_mean": raw_values["cka"].mean(axis=0),
        "cka_std": raw_values["cka"].std(axis=0, ddof=1) if raw_values["cka"].shape[0] > 1 else np.zeros(NUM_TASKS),
        "drift_mean": raw_values["drift"].mean(axis=0),
        "drift_std": raw_values["drift"].std(axis=0, ddof=1)
        if raw_values["drift"].shape[0] > 1
        else np.zeros(NUM_TASKS),
    }


def main():
    args = parse_args()
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Device] Using {device}")

    heldout_loader = get_task1_heldout_loader(
        data_root=args.data_root,
        heldout_size=args.heldout_size,
        batch_size=args.batch_size,
        heldout_seed=args.heldout_seed,
    )
    print(f"[Data] Held-out Task-1 set size: {len(heldout_loader.dataset)}")
    print(f"[Seeds] Evaluating seeds: {args.seeds}")

    ours_raw = {"cka": [], "drift": []}
    derpp_raw = {"cka": [], "drift": []}

    for seed in args.seeds:
        ours_features = extract_features_across_tasks_for_seed(
            method_name="ours",
            seed=seed,
            checkpoint_pattern=args.ours_pattern,
            dataloader=heldout_loader,
            output_dir=output_dir,
            device=device,
        )
        derpp_features = extract_features_across_tasks_for_seed(
            method_name="derpp",
            seed=seed,
            checkpoint_pattern=args.derpp_pattern,
            dataloader=heldout_loader,
            output_dir=output_dir,
            device=device,
        )

        ours_cka, ours_drift = compute_curves(ours_features)
        derpp_cka, derpp_drift = compute_curves(derpp_features)

        ours_raw["cka"].append(ours_cka)
        ours_raw["drift"].append(ours_drift)
        derpp_raw["cka"].append(derpp_cka)
        derpp_raw["drift"].append(derpp_drift)

    ours_raw["cka"] = np.stack(ours_raw["cka"], axis=0)
    ours_raw["drift"] = np.stack(ours_raw["drift"], axis=0)
    derpp_raw["cka"] = np.stack(derpp_raw["cka"], axis=0)
    derpp_raw["drift"] = np.stack(derpp_raw["drift"], axis=0)

    ours_summary = compute_summary(ours_raw)
    derpp_summary = compute_summary(derpp_raw)
    tasks = list(range(1, NUM_TASKS + 1))

    save_plot(
        tasks=tasks,
        ours_mean=ours_summary["cka_mean"],
        ours_std=ours_summary["cka_std"],
        derpp_mean=derpp_summary["cka_mean"],
        derpp_std=derpp_summary["cka_std"],
        ylabel="CKA similarity",
        output_path=output_dir / "cka_similarity_curve.png",
    )
    save_plot(
        tasks=tasks,
        ours_mean=ours_summary["drift_mean"],
        ours_std=ours_summary["drift_std"],
        derpp_mean=derpp_summary["drift_mean"],
        derpp_std=derpp_summary["drift_std"],
        ylabel="Average feature drift",
        output_path=output_dir / "feature_drift_curve.png",
    )
    save_summary_csv(
        tasks=tasks,
        ours_summary=ours_summary,
        derpp_summary=derpp_summary,
        output_path=output_dir / "cka_drift_values.csv",
    )
    save_raw_seed_csv(
        tasks=tasks,
        ours_raw=ours_raw,
        derpp_raw=derpp_raw,
        seeds=args.seeds,
        output_path=output_dir / "cka_drift_values_per_seed.csv",
    )

    print("\nSaved outputs:")
    print(output_dir / "cka_similarity_curve.png")
    print(output_dir / "feature_drift_curve.png")
    print(output_dir / "cka_drift_values.csv")
    print(output_dir / "cka_drift_values_per_seed.csv")


if __name__ == "__main__":
    main()
