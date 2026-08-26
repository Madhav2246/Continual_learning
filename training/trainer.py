import torch
import copy
import torch.nn.functional as F

from memory.buffer import MemoryBuffer
from training.losses import total_loss_fn
from training.ewc import compute_fisher, clone_params, ewc_penalty


class Trainer:
    def __init__(self, model, device, config):
        self.model = model
        self.device = device
        self.config = config

        self.optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

        # 🔥 BETTER LR SCHEDULER
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=config["epochs"]
        )

        self.memory = MemoryBuffer(capacity=config["memory_size"])

        self.use_replay = config.get("use_replay", True)
        self.use_logit_distill = config.get("use_logit_distill", True)
        self.use_feature_distill = config.get("use_feature_distill", True)
        self.use_ewc = config.get("use_ewc", True)

        self.fisher = None
        self.prev_params = None
        self.old_model = None

    def train_task(self, task_id, train_loader):

        self.model.train()

        for epoch in range(self.config["epochs"]):

            total_loss = 0

            for x, y in train_loader:

                x, y = x.to(self.device), y.to(self.device)

                if self.use_replay:
                    replay = self.memory.sample(128)
                    if replay is not None:
                        x = torch.cat([x, replay["x"].to(self.device)])
                        y = torch.cat([y, replay["y"].to(self.device)])

                outputs, features = self.model(x, return_features=True)

                old_features = None
                old_outputs = None
                if self.old_model is not None and (self.use_feature_distill or self.use_logit_distill):
                    with torch.no_grad():
                        old_outputs, old_features = self.old_model(x, return_features=True)

                ewc_loss = 0.0
                if self.use_ewc and self.fisher is not None:
                    ewc_loss = ewc_penalty(self.model, self.fisher, self.prev_params)

                loss, ce_loss, feat_loss, kd_loss, ewc_term = total_loss_fn(
                    outputs,
                    y,
                    features,
                    old_features if self.use_feature_distill else None,
                    old_outputs if self.use_logit_distill else None,
                    ewc_loss,
                    self.config,
                )
                

                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

                total_loss += loss.item()

            self.scheduler.step()

            print(f"[Task {task_id}] Epoch {epoch+1} | Loss: {total_loss:.4f}")

        # Save memory
        for x, y in train_loader:
            self.memory.add_samples(x, y, task_id)

    def after_task(self, task_id, train_loader):
        self.fisher = compute_fisher(self.model, train_loader, self.device)
        self.prev_params = clone_params(self.model)
        self.old_model = copy.deepcopy(self.model).eval()