import json
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "logs"
METHODS = ["er", "derpp", "ours_no_feat", "ours_no_ewc", "ours"]
SEEDS = [1, 2, 3, 4, 5]
COPYABLE_METHODS = {"er", "derpp", "ours"}


def latest_log_dir(method: str, seed: int) -> Path:
    matches = sorted(OUTPUT_ROOT.glob(f"cifar_{method}_seed{seed}_*"))
    for candidate in reversed(matches):
        if (candidate / "summary.json").exists():
            return candidate
    if not matches:
        raise FileNotFoundError(f"No log directory found for {method} seed {seed}")
    raise FileNotFoundError(f"No completed log directory found for {method} seed {seed}")


def ablation_dir(method: str, seed: int) -> Path:
    return OUTPUT_ROOT / f"cifar_{method}_seed{seed}_ablation"


def copy_existing_run(method: str, seed: int) -> None:
    src = latest_log_dir(method, seed)
    dest = ablation_dir(method, seed)
    if dest.exists():
        return
    dest.mkdir(parents=True, exist_ok=True)

    for name in ("config.json", "summary.json", "metrics.json", "log.txt"):
        src_path = src / name
        if src_path.exists():
            shutil.copy2(src_path, dest / name)

    with open(dest / "summary.json", "r", encoding="utf-8") as handle:
        summary = json.load(handle)

    with open(dest / "run_info.json", "w", encoding="utf-8") as handle:
        json.dump(
            {
                "dataset": "cifar",
                "method": method,
                "seed": seed,
                "source_log_dir": str(src.relative_to(PROJECT_ROOT)),
                "summary": summary,
                "reused_existing_run": True,
            },
            handle,
            indent=2,
        )

    print(f"[Reused] {dest}")


def copy_artifacts(method: str, seed: int) -> None:
    src = latest_log_dir(method, seed)
    dest = ablation_dir(method, seed)
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True, exist_ok=True)

    for name in ("config.json", "summary.json", "metrics.json", "log.txt"):
        src_path = src / name
        if src_path.exists():
            shutil.copy2(src_path, dest / name)

    with open(dest / "summary.json", "r", encoding="utf-8") as handle:
        summary = json.load(handle)

    with open(dest / "run_info.json", "w", encoding="utf-8") as handle:
        json.dump({
            "dataset": "cifar",
            "method": method,
            "seed": seed,
            "source_log_dir": str(src.relative_to(PROJECT_ROOT)),
            "summary": summary,
        }, handle, indent=2)

    print(f"[Saved] {dest}")


def main() -> None:
    for method in METHODS:
        for seed in SEEDS:
            if ablation_dir(method, seed).exists():
                print(f"[Skip] {method} seed {seed} already has ablation outputs")
                continue

            if method in COPYABLE_METHODS:
                try:
                    copy_existing_run(method, seed)
                    continue
                except FileNotFoundError:
                    pass

            print(f"\n=== Running {method} seed {seed} ===")
            subprocess.run(
                [sys.executable, "experiments/run_experiment.py", "--dataset", "cifar", "--method", method, "--seed", str(seed)],
                cwd=PROJECT_ROOT,
                check=True,
            )
            copy_artifacts(method, seed)

    print("\nAll component ablation runs completed.")


if __name__ == "__main__":
    main()
