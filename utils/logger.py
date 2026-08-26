import os
import json
from datetime import datetime


class Logger:
    def __init__(self, log_dir="outputs/logs", experiment_name="exp"):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.exp_name = f"{experiment_name}_{timestamp}"
        self.log_path = os.path.join(log_dir, self.exp_name)

        os.makedirs(self.log_path, exist_ok=True)

        self.metrics_file = os.path.join(self.log_path, "metrics.json")
        self.config_file = os.path.join(self.log_path, "config.json")
        self.summary_file = os.path.join(self.log_path, "summary.json")
        self.log_file = os.path.join(self.log_path, "log.txt")

        self.metrics = []

        print(f"[Logger] Logs will be saved to: {self.log_path}")

    # =============================
    # Save config
    # =============================
    def log_config(self, config):
        with open(self.config_file, "w") as f:
            json.dump(config, f, indent=4)

    # =============================
    # Save metrics
    # =============================
    def log_metrics(self, step, metrics_dict):
        entry = {
            "step": step,
            **metrics_dict
        }

        self.metrics.append(entry)

        with open(self.metrics_file, "w") as f:
            json.dump(self.metrics, f, indent=4)

    # =============================
    # Save final summary
    # =============================
    def log_summary(self, avg_acc, bwt, fwt):
        summary = {
            "final_avg_accuracy": avg_acc,
            "backward_transfer": bwt,
            "forward_transfer": fwt
        }

        with open(self.summary_file, "w") as f:
            json.dump(summary, f, indent=4)

    # =============================
    # Save logs to file + print
    # =============================
    def log_message(self, message):
        print(f"[LOG] {message}")

        with open(self.log_file, "a") as f:
            f.write(message + "\n")