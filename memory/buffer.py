import torch
import random
from memory.selection import balanced_selection


class MemoryBuffer:
    def __init__(self, capacity, store_logits=False):
        self.capacity = capacity
        self.store_logits = store_logits

        self.x = []
        self.y = []
        self.task_ids = []
        self.logits = []

    # ==========================================
    # Add samples + maintain buffer
    # ==========================================
    def add_samples(self, x, y, task_id, logits=None):

        for i in range(len(x)):
            self.x.append(x[i].cpu())
            self.y.append(y[i].item() if hasattr(y[i], "item") else y[i])
            self.task_ids.append(task_id)

            if self.store_logits:
                self.logits.append(logits[i].cpu())

        # 🔥 Apply selection when overflow
        if len(self.x) > self.capacity:

            buffer = {
                "x": torch.stack(self.x),
                "y": torch.tensor(self.y),
                "task_ids": torch.tensor(self.task_ids)
            }

            if self.store_logits:
                buffer["logits"] = torch.stack(self.logits)

            new_buffer = balanced_selection(buffer, self.capacity)

            # Convert back to list format
            self.x = [x for x in new_buffer["x"]]
            self.y = [int(y) for y in new_buffer["y"]]
            self.task_ids = [int(t) for t in new_buffer["task_ids"]]

            if self.store_logits:
                self.logits = [l for l in new_buffer["logits"]]

    # ==========================================
    # Sample batch
    # ==========================================
    def sample(self, size):
        if len(self.x) == 0:
            return None

        size = min(size, len(self.x))
        indices = torch.randperm(len(self.x))[:size]

        batch = {
            "x": torch.stack([self.x[i] for i in indices]),
            "y": torch.tensor([self.y[i] for i in indices])
        }

        if self.store_logits:
            batch["logits"] = torch.stack([self.logits[i] for i in indices])

        return batch

    # ==========================================
    # Get full buffer (for GDumb)
    # ==========================================
    def get_all(self):
        data = {
            "x": torch.stack(self.x),
            "y": torch.tensor(self.y),
            "task_ids": torch.tensor(self.task_ids),
        }

        if self.store_logits:
            data["logits"] = torch.stack(self.logits)

        return data
