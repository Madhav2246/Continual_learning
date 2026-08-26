import random
import numpy as np
import torch
import os


def set_seed(seed=42):
    print(f"[Seed] Setting seed = {seed}")

    # Python
    random.seed(seed)

    # Numpy
    np.random.seed(seed)

    # PyTorch
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # Environment
    os.environ["PYTHONHASHSEED"] = str(seed)

    # cuDNN
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # 🔥 NEW (important for full determinism)
    torch.use_deterministic_algorithms(True)

    # Optional: safer for dataloader randomness
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"