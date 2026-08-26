import torch
from memory.buffer import MemoryBuffer


class TrainerER:
    def __init__(self, model, device, config):
        self.model = model
        self.device = device
        self.config = config

        self.optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        self.memory = MemoryBuffer(capacity=config["memory_size"])

    def train_task(self, task_id, dataloader):
        self.model.train()

        for epoch in range(self.config["epochs"]):
            total_loss = 0

            for x, y in dataloader:
                x, y = x.to(self.device), y.to(self.device)

                # 🔁 Replay ONLY
                mem = self.memory.sample(64)
                if mem:
                    x_mem = mem["x"].to(self.device)
                    y_mem = mem["y"].to(self.device)

                    x = torch.cat([x, x_mem])
                    y = torch.cat([y, y_mem])

                outputs = self.model(x)
                loss = torch.nn.functional.cross_entropy(outputs, y)

                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

                total_loss += loss.item()

                self.memory.add_samples(x.cpu(), y.cpu(), task_id)

            print(f"[ER][Task {task_id}] Epoch {epoch+1} Loss: {total_loss/len(dataloader):.4f}")

    def after_task(self, *args):
        pass