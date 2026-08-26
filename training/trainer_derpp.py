import torch
import torch.nn.functional as F
from memory.buffer import MemoryBuffer


class TrainerDERPP:
    def __init__(self, model, device, config):
        self.model = model
        self.device = device
        self.config = config

        self.optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

        # 🔥 store logits too
        self.memory = MemoryBuffer(
            capacity=config["memory_size"],
            store_logits=True
        )

        self.alpha = 0.5  # MSE weight
        self.beta = 0.5   # CE replay weight

    def train_task(self, task_id, dataloader):
        self.model.train()

        for epoch in range(self.config["epochs"]):
            total_loss = 0

            for x, y in dataloader:
                x, y = x.to(self.device), y.to(self.device)

                outputs = self.model(x)

                loss = F.cross_entropy(outputs, y)

                # 🔁 Replay
                mem = self.memory.sample(64)

                if mem:
                    x_mem = mem["x"].to(self.device)
                    y_mem = mem["y"].to(self.device)
                    logits_mem = mem["logits"].to(self.device)

                    outputs_mem = self.model(x_mem)

                    # 🔥 DER++
                    loss += self.alpha * F.mse_loss(outputs_mem, logits_mem)
                    loss += self.beta * F.cross_entropy(outputs_mem, y_mem)

                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

                total_loss += loss.item()

                # store logits
                self.memory.add_samples(
                    x.detach().cpu(),
                    y.detach().cpu(),
                    task_id,
                    logits=outputs.detach().cpu()
                )

            print(f"[DER++] Task {task_id} Epoch {epoch+1} Loss: {total_loss/len(dataloader):.4f}")

    def after_task(self, *args):
        pass