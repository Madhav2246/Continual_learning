import torch
import torch.nn.functional as F


# ==========================================
# Compute Fisher Information Matrix
# ==========================================
def compute_fisher(model, dataloader, device, max_samples=1024):

    model.eval()

    fisher = {
        n: torch.zeros_like(p, device=device)
        for n, p in model.named_parameters()
        if p.requires_grad
    }

    total_samples = 0

    for x, y in dataloader:
        x, y = x.to(device), y.to(device)

        model.zero_grad()

        outputs = model(x)  # 🔥 FIXED
        loss = F.cross_entropy(outputs, y)
        loss.backward()

        for n, p in model.named_parameters():
            if p.grad is not None:
                fisher[n] += p.grad.detach() ** 2

        total_samples += 1

        # 🔥 SPEED CONTROL (important for CIFAR/Tiny)
        if total_samples >= max_samples:
            break

    for n in fisher:
        fisher[n] /= total_samples

    return fisher


# ==========================================
# Store previous parameters
# ==========================================
def clone_params(model):
    return {
        n: p.clone().detach()
        for n, p in model.named_parameters()
        if p.requires_grad
    }


# ==========================================
# EWC penalty
# ==========================================
def ewc_penalty(model, fisher, prev_params):

    loss = 0

    for n, p in model.named_parameters():
        if n in fisher:
            loss += (fisher[n] * (p - prev_params[n]) ** 2).sum()

    return loss