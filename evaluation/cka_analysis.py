import argparse
import json
import math
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import ttest_rel
from torch.utils.data import DataLoader, Subset, TensorDataset
from torchvision import datasets, transforms

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.model import ContinualModel


N_CLASSES = 100
N_TASKS = 10
CLASSES_PER_TASK = 10


def parse_args():
    parser = argparse.ArgumentParser(description="CKA drift analysis for Split-CIFAR-100")
    parser.add_argument("--checkpoint-root", type=Path, default=Path("checkpoints"))
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--methods", nargs="+", default=["ours", "derpp"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    parser.add_argument("--max-samples", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--subset-seed", type=int, default=0)
    parser.add_argument("--figure-path", type=Path, default=Path("figures/cka_comparison.png"))
    parser.add_argument("--results-path", type=Path, default=Path("cka_results.json"))
    return parser.parse_args()


def center_gram(gram):
    row_mean = gram.mean(dim=1, keepdim=True)
    col_mean = gram.mean(dim=0, keepdim=True)
    return gram - row_mean - col_mean + gram.mean()


def hsic_linear(x, y):
    if x.size(0) != y.size(0):
        raise ValueError("CKA inputs must have the same number of samples.")
    if x.size(0) < 2:
        raise ValueError("CKA requires at least two samples.")

    x = x.to(torch.float64)
    y = y.to(torch.float64)

    gram_x = center_gram(x @ x.t())
    gram_y = center_gram(y @ y.t())
    return (gram_x * gram_y).sum() / ((x.size(0) - 1) ** 2)


def linear_cka(x, y):
    hsic_xy = hsic_linear(x, y)
    hsic_xx = hsic_linear(x, x)
    hsic_yy = hsic_linear(y, y)
    denom = torch.sqrt(torch.clamp(hsic_xx * hsic_yy, min=1e-12))
    return (hsic_xy / denom).item()


def build_task_subset(data_root, task_idx, max_samples, subset_seed):
    dataset = datasets.CIFAR100(
        root=str(data_root),
        train=True,
        download=False,
        transform=transforms.ToTensor(),
    )

    cls_start = task_idx * CLASSES_PER_TASK
    cls_end = cls_start + CLASSES_PER_TASK
    indices = [i for i, label in enumerate(dataset.targets) if cls_start <= label < cls_end]

    generator = torch.Generator().manual_seed(subset_seed + task_idx)
    order = torch.randperm(len(indices), generator=generator).tolist()
    selected = [indices[i] for i in order[: min(max_samples, len(indices))]]
    return Subset(dataset, selected)


def build_task_subset_from_buffer(buffer_path, task_idx, max_samples, subset_seed):
    buffer_data = torch.load(buffer_path, map_location="cpu")
    if "task_ids" not in buffer_data:
        raise KeyError(f"Buffer snapshot {buffer_path} does not contain task_ids.")

    task_mask = buffer_data["task_ids"] == task_idx
    x = buffer_data["x"][task_mask]
    y = buffer_data["y"][task_mask]

    if x.numel() == 0:
        raise ValueError(f"No samples for task index {task_idx} found in {buffer_path}.")

    generator = torch.Generator().manual_seed(subset_seed + task_idx)
    order = torch.randperm(x.size(0), generator=generator)[: min(max_samples, x.size(0))]
    return TensorDataset(x[order], y[order])


def strip_module_prefix(state_dict):
    if not state_dict:
        return state_dict

    if all(key.startswith("module.") for key in state_dict):
        return {key[len("module."):]: value for key, value in state_dict.items()}
    return state_dict


def extract_state_dict(checkpoint):
    if isinstance(checkpoint, dict):
        for key in ("state_dict", "model_state_dict", "model"):
            value = checkpoint.get(key)
            if isinstance(value, dict):
                return strip_module_prefix(value)

        tensor_dict = {
            key: value for key, value in checkpoint.items() if isinstance(value, torch.Tensor)
        }
        if tensor_dict:
            return strip_module_prefix(tensor_dict)

    raise ValueError("Unsupported checkpoint format. Expected a state_dict-like object.")


def load_model_from_checkpoint(checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location=device)

    if isinstance(checkpoint, torch.nn.Module):
        model = checkpoint
    else:
        model = ContinualModel(dataset="cifar", n_classes=N_CLASSES)
        model.load_state_dict(extract_state_dict(checkpoint), strict=True)

    if not hasattr(model, "layer4"):
        if hasattr(model, "backbone") and hasattr(model.backbone, "layer4"):
            model.layer4 = model.backbone.layer4
        else:
            raise AttributeError(
                f"Model loaded from {checkpoint_path} does not expose layer4 for the hook."
            )

    return model.to(device).eval()


def extract_embeddings(model, dataloader, device):
    captured = {}
    embeddings = []

    def hook(_module, _inputs, output):
        captured["layer4"] = output.detach()

    handle = model.layer4.register_forward_hook(hook)

    try:
        with torch.no_grad():
            for inputs, _targets in dataloader:
                inputs = inputs.to(device, non_blocking=True)
                captured.clear()
                _ = model(inputs)
                layer4_output = captured.get("layer4")
                if layer4_output is None:
                    raise RuntimeError("layer4 hook did not capture any activations.")

                pooled = F.adaptive_avg_pool2d(layer4_output, output_size=1)
                embeddings.append(torch.flatten(pooled, 1).cpu())
    finally:
        handle.remove()

    return torch.cat(embeddings, dim=0)


def summarize_method(method_results):
    per_seed_means = []
    per_task = {}

    for task_id in range(2, N_TASKS + 1):
        scores = [seed_scores[f"task_{task_id}"] for seed_scores in method_results.values()]
        per_task[f"task_{task_id}"] = {
            "mean": float(np.mean(scores)),
            "std": float(np.std(scores, ddof=1)) if len(scores) > 1 else 0.0,
        }

    for seed_scores in method_results.values():
        task_scores = [seed_scores[f"task_{task_id}"] for task_id in range(2, N_TASKS + 1)]
        per_seed_means.append(float(np.mean(task_scores)))

    return {
        "per_task": per_task,
        "per_seed_means": per_seed_means,
        "mean_cka": float(np.mean(per_seed_means)),
        "std_cka": float(np.std(per_seed_means, ddof=1)) if len(per_seed_means) > 1 else 0.0,
    }


def save_plot(summaries, figure_path):
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    x = np.arange(2, N_TASKS + 1)
    colors = {"ours": "#1f77b4", "derpp": "#d62728"}
    labels = {"ours": "Ours", "derpp": "DER++"}

    plt.figure(figsize=(8, 5))
    for method, summary in summaries.items():
        means = np.array([summary["per_task"][f"task_{task_id}"]["mean"] for task_id in x])
        stds = np.array([summary["per_task"][f"task_{task_id}"]["std"] for task_id in x])
        color = colors.get(method, None)
        label = labels.get(method, method)

        plt.plot(x, means, marker="o", linewidth=2, color=color, label=label)
        plt.fill_between(x, means - stds, means + stds, alpha=0.2, color=color)

    plt.xlabel("Task Index")
    plt.ylabel("CKA Score")
    plt.xticks(x)
    plt.ylim(0.0, 1.0)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(figure_path, dpi=300)
    plt.close()


def print_per_task_summary(summaries):
    print("\nPer-task CKA (mean +/- std across seeds)")
    for task_id in range(2, N_TASKS + 1):
        ours = summaries["ours"]["per_task"][f"task_{task_id}"]
        derpp = summaries["derpp"]["per_task"][f"task_{task_id}"]
        print(
            f"Task {task_id}: "
            f"Ours {ours['mean']:.3f} +/- {ours['std']:.3f} | "
            f"DER++ {derpp['mean']:.3f} +/- {derpp['std']:.3f}"
        )


def print_summary_table(summaries, p_value):
    print("\nMethod       | Mean CKA | Std   | p-value vs other")
    print(
        f"Ours         | {summaries['ours']['mean_cka']:.3f}    | "
        f"{summaries['ours']['std_cka']:.3f} | -"
    )
    print(
        f"DER++        | {summaries['derpp']['mean_cka']:.3f}    | "
        f"{summaries['derpp']['std_cka']:.3f} | {p_value:.5f}"
    )


def verify_checkpoints(checkpoint_root, methods, seeds):
    missing = []
    for method in methods:
        for seed in seeds:
            for task_id in range(1, N_TASKS + 1):
                path = checkpoint_root / method / f"seed{seed}" / f"task{task_id}_model.pth"
                if not path.exists():
                    missing.append(str(path))
    return missing


def main():
    args = parse_args()
    methods = args.methods
    seeds = args.seeds

    missing = verify_checkpoints(args.checkpoint_root, methods, seeds)
    if missing:
        missing_preview = "\n".join(missing[:10])
        raise FileNotFoundError(
            "Missing required checkpoints for CKA analysis.\n"
            f"Expected layout: {args.checkpoint_root}/{{method}}/seed{{seed}}/task{{t}}_model.pth\n"
            f"Missing files: {len(missing)} total.\n{missing_preview}"
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[CKA] Using device: {device}")

    raw_results = {
        "dataset": "split_cifar100",
        "task_range": list(range(2, N_TASKS + 1)),
        "methods": {},
        "assumptions": {
            "sample_source": (
                "task{t}_buffer.pt snapshots when available, otherwise a deterministic subset "
                "of the task training split with eval transform as a proxy"
            ),
            "max_samples_per_task": args.max_samples,
        },
    }

    summaries = {}
    for method in methods:
        print(f"\n[CKA] Processing method: {method}")
        method_results = {}

        for seed in seeds:
            print(f"[CKA]  Seed {seed}")
            seed_results = {}

            for current_task in range(2, N_TASKS + 1):
                previous_task = current_task - 1
                before_path = (
                    args.checkpoint_root / method / f"seed{seed}" / f"task{previous_task}_model.pth"
                )
                after_path = (
                    args.checkpoint_root / method / f"seed{seed}" / f"task{current_task}_model.pth"
                )
                buffer_path = (
                    args.checkpoint_root / method / f"seed{seed}" / f"task{previous_task}_buffer.pt"
                )

                before_model = load_model_from_checkpoint(before_path, device)
                after_model = load_model_from_checkpoint(after_path, device)

                if buffer_path.exists():
                    subset = build_task_subset_from_buffer(
                        buffer_path=buffer_path,
                        task_idx=previous_task - 1,
                        max_samples=args.max_samples,
                        subset_seed=args.subset_seed,
                    )
                else:
                    subset = build_task_subset(
                        data_root=args.data_root,
                        task_idx=previous_task - 1,
                        max_samples=args.max_samples,
                        subset_seed=args.subset_seed,
                    )

                inputs = DataLoader(
                    subset,
                    batch_size=args.batch_size,
                    shuffle=False,
                    num_workers=0,
                    pin_memory=torch.cuda.is_available(),
                )
                before_features = extract_embeddings(before_model, inputs, device)
                after_features = extract_embeddings(after_model, inputs, device)
                score = linear_cka(before_features, after_features)
                seed_results[f"task_{current_task}"] = float(score)

                print(
                    f"[CKA]    Task {current_task}: "
                    f"CKA(before training T{current_task}, after training T{current_task}) = {score:.4f}"
                )

            method_results[str(seed)] = seed_results

        raw_results["methods"][method] = method_results
        summaries[method] = summarize_method(method_results)

    ours_means = summaries["ours"]["per_seed_means"]
    derpp_means = summaries["derpp"]["per_seed_means"]
    ttest = ttest_rel(ours_means, derpp_means)
    p_value = float(ttest.pvalue)

    raw_results["summary"] = summaries
    raw_results["paired_ttest"] = {
        "statistic": float(ttest.statistic) if not math.isnan(ttest.statistic) else None,
        "pvalue": p_value,
    }

    args.results_path.parent.mkdir(parents=True, exist_ok=True)
    with args.results_path.open("w", encoding="utf-8") as handle:
        json.dump(raw_results, handle, indent=2)

    save_plot(summaries, args.figure_path)
    print_per_task_summary(summaries)
    print_summary_table(summaries, p_value)

    print("\nFinal mean CKA numbers for paper:")
    print(f"Ours  : {summaries['ours']['mean_cka']:.4f} +/- {summaries['ours']['std_cka']:.4f}")
    print(f"DER++ : {summaries['derpp']['mean_cka']:.4f} +/- {summaries['derpp']['std_cka']:.4f}")
    print(f"Paired t-test p-value: {p_value:.5f}")


if __name__ == "__main__":
    main()
