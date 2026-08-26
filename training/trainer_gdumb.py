import torch
from memory.buffer import MemoryBuffer


class TrainerGDumb:
    def __init__(self, model, device, config):
        self.model = model
        self.device = device
        self.config = config

        self.memory = MemoryBuffer(capacity=config["memory_size"])

    def train_task(self, task_id, dataloader):
        print(f"[GDumb] Storing Task {task_id} data...")

        for x, y in dataloader:
            self.memory.add_samples(x, y, task_id)

    def after_task(self, task_id, dataloader):
        pass

    def final_train(self):
        print("\n🔥 [GDumb] Training ONLY on memory buffer...")

        self.model.train()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=1e-3)

        mem = self.memory.get_all()

        x = mem["x"].to(self.device)
        y = mem["y"].to(self.device)

        dataset = torch.utils.data.TensorDataset(x, y)
        loader = torch.utils.data.DataLoader(dataset, batch_size=128, shuffle=True)

        for epoch in range(self.config["epochs"] * 3):  # train longer
            total_loss = 0

            for xb, yb in loader:
                outputs = self.model(xb)
                loss = torch.nn.functional.cross_entropy(outputs, yb)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                total_loss += loss.item()

            print(f"[GDumb] Epoch {epoch+1} Loss: {total_loss/len(loader):.4f}")