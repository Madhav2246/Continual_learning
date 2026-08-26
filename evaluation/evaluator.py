import torch

class Evaluator:
    def __init__(self, model, device):
        self.model = model
        self.device = device

    def evaluate_task(self, dataloader):
        self.model.eval()
        correct, total = 0, 0

        with torch.no_grad():
            for x, y in dataloader:
                x, y = x.to(self.device), y.to(self.device)

                outputs = self.model(x)
                preds = torch.argmax(outputs, dim=1)

                correct += (preds == y).sum().item()
                total += y.size(0)

        return 100.0 * correct / total if total > 0 else 0.0

    def evaluate_all(self, task_loaders, current_task):
        results = []

        for t in range(current_task + 1):
            _, test_loader = task_loaders[t]
            acc = self.evaluate_task(test_loader)
            print(f"[Eval] Task {t} Accuracy: {acc:.2f}%")
            results.append(acc)

        return results