import argparse
from pathlib import Path
import sys

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.seed import set_seed
from utils.logger import Logger

from models.model import ContinualModel

from training.trainer import Trainer
from training.trainer_er import TrainerER
from training.trainer_gdumb import TrainerGDumb
from training.trainer_derpp import TrainerDERPP

from evaluation.evaluator import Evaluator
from evaluation.metrics import compute_metrics
from evaluation.plots import plot_accuracy_matrix, plot_avg_accuracy

from data_loaders.mnist import get_split_mnist
from data_loaders.cifar100 import get_cifar100_class_incremental
from data_loaders.tiny_imagenet import get_split_tinyimagenet


def save_task_checkpoint(model, method, seed, task_number, checkpoint_root):
    checkpoint_dir = Path(checkpoint_root) / method / f"seed{seed}"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = checkpoint_dir / f"task{task_number}_model.pth"

    torch.save({"model_state_dict": model.state_dict()}, checkpoint_path)
    print(f"[Checkpoint] Saved: {checkpoint_path}")


def save_buffer_snapshot(trainer, method, seed, task_number, checkpoint_root):
    if not hasattr(trainer, "memory") or len(trainer.memory.x) == 0:
        return

    checkpoint_dir = Path(checkpoint_root) / method / f"seed{seed}"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    buffer_path = checkpoint_dir / f"task{task_number}_buffer.pt"

    torch.save(trainer.memory.get_all(), buffer_path)
    print(f"[Checkpoint] Saved buffer snapshot: {buffer_path}")


def build_experiment_config(dataset, method="ours"):
    if dataset == "mnist":
        base = {
            "epochs": 10,
            "lambda_ewc": 0.4,
            "lambda_feat": 0.5,
            "lambda_kd": 0.1,
            "use_replay": True,
            "use_logit_distill": True,
            "use_feature_distill": True,
            "use_ewc": True,
            "memory_size": 2000,
        }
        if method == "er":
            base.update({"use_logit_distill": False, "use_feature_distill": False, "use_ewc": False})
        elif method == "ours_no_feat":
            base.update({"use_feature_distill": False})
        elif method == "ours_no_ewc":
            base.update({"use_ewc": False})
        return base, get_split_mnist(batch_size=128), 10

    if dataset == "cifar":
        base = {
            "epochs": 30,
            "lambda_ewc": 0.3,
            "lambda_feat": 0.5,
            "lambda_kd": 0.1,
            "use_replay": True,
            "use_logit_distill": True,
            "use_feature_distill": True,
            "use_ewc": True,
            "memory_size": 10000,
        }
        if method == "er":
            base.update({"use_logit_distill": False, "use_feature_distill": False, "use_ewc": False})
        elif method == "ours_no_feat":
            base.update({"use_feature_distill": False})
        elif method == "ours_no_ewc":
            base.update({"use_ewc": False})
        return base, get_cifar100_class_incremental(n_tasks=10, batch_size=128), 100

    if dataset == "tiny":
        base = {
            "epochs": 30,
            "lambda_ewc": 0.3,
            "lambda_feat": 0.5,
            "lambda_kd": 0.1,
            "use_replay": True,
            "use_logit_distill": True,
            "use_feature_distill": True,
            "use_ewc": True,
            "memory_size": 12000,
        }
        if method == "er":
            base.update({"use_logit_distill": False, "use_feature_distill": False, "use_ewc": False})
        elif method == "ours_no_feat":
            base.update({"use_feature_distill": False})
        elif method == "ours_no_ewc":
            base.update({"use_ewc": False})
        return base, get_split_tinyimagenet(n_tasks=10, batch_size=64), 200

    raise ValueError("Unknown dataset")


def build_trainer(method, model, device, config):
    if method == "er":
        return TrainerER(model, device, config)
    if method == "gdumb":
        return TrainerGDumb(model, device, config)
    if method == "derpp":
        return TrainerDERPP(model, device, config)
    return Trainer(model, device, config)


def run_experiment(dataset="cifar", method="ours", seed=42, checkpoint_root="checkpoints"):
    set_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Device] Using: {device}")

    config, task_loaders, n_classes = build_experiment_config(dataset, method)

    logger = Logger(experiment_name=f"{dataset}_{method}_seed{seed}")
    logger.log_config({**config, "seed": seed})

    model = ContinualModel(dataset, n_classes).to(device)
    trainer = build_trainer(method, model, device, config)
    evaluator = Evaluator(model, device)

    acc_matrix = []
    n_tasks = len(task_loaders)

    for task_id, (train_loader, _test_loader) in enumerate(task_loaders):
        task_number = task_id + 1
        print(f"\nTraining Task {task_number}")

        trainer.train_task(task_id, train_loader)

        if method not in ["er", "gdumb", "derpp"]:
            trainer.after_task(task_id, train_loader)

        save_task_checkpoint(model, method, seed, task_number, checkpoint_root)
        save_buffer_snapshot(trainer, method, seed, task_number, checkpoint_root)

        results = evaluator.evaluate_all(task_loaders, task_id)
        while len(results) < n_tasks:
            results.append(0.0)

        acc_matrix.append(results)
        logger.log_metrics(task_id, {"task_acc": results})

    if method == "gdumb":
        trainer.final_train()
        save_task_checkpoint(model, method, seed, n_tasks, checkpoint_root)

        results = evaluator.evaluate_all(task_loaders, n_tasks - 1)
        while len(results) < n_tasks:
            results.append(0.0)
        acc_matrix.append(results)

    avg_acc, bwt, fwt = compute_metrics(acc_matrix)
    logger.log_summary(avg_acc, bwt, fwt)

    print("\n=== FINAL RESULTS ===")
    print(f"Avg Acc: {avg_acc:.2f}")
    print(f"BWT: {bwt:.2f}")
    print(f"FWT: {fwt:.2f}")

    plot_accuracy_matrix(acc_matrix, f"outputs/{dataset}_{method}_matrix.png")
    plot_avg_accuracy(acc_matrix, f"outputs/{dataset}_{method}_avg.png")

    return acc_matrix


def parse_args():
    parser = argparse.ArgumentParser(description="Run continual learning experiments")
    parser.add_argument("--dataset", default="cifar", choices=["mnist", "cifar", "tiny"])
    parser.add_argument(
        "--method",
        default="ours",
        choices=["ours", "ours_no_feat", "ours_no_ewc", "er", "gdumb", "derpp"],
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint-root", default="checkpoints")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_experiment(
        dataset=args.dataset,
        method=args.method,
        seed=args.seed,
        checkpoint_root=args.checkpoint_root,
    )
