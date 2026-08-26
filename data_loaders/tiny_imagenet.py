import os
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Dataset
import numpy as np
import random


# ===============================
# Dataset wrapper
# ===============================
class SubsetDataset(Dataset):
    def __init__(self, dataset, indices):
        self.dataset = dataset
        self.indices = indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        return self.dataset[self.indices[idx]]


# ===============================
# TinyImageNet loader
# ===============================
def get_split_tinyimagenet(
    n_tasks=10,
    batch_size=64,
    seed=42,
    data_root="./data/tiny-imagenet-200"
):

    random.seed(seed)
    np.random.seed(seed)

    # 🔥 Transforms (strong)
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(64),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(
            (0.4802, 0.4481, 0.3975),
            (0.2770, 0.2691, 0.2821)
        )
    ])

    test_transform = transforms.Compose([
        transforms.Resize(64),
        transforms.CenterCrop(64),
        transforms.ToTensor(),
        transforms.Normalize(
            (0.4802, 0.4481, 0.3975),
            (0.2770, 0.2691, 0.2821)
        )
    ])

    # Load datasets
    train_dataset = datasets.ImageFolder(
        root=os.path.join(data_root, "train"),
        transform=train_transform
    )

    test_dataset = datasets.ImageFolder(
        root=os.path.join(data_root, "val"),
        transform=test_transform
    )

    num_classes = 200
    classes = list(range(num_classes))
    random.shuffle(classes)

    classes_per_task = num_classes // n_tasks
    tasks = []

    print(f"[TinyImageNet] {n_tasks} tasks, {classes_per_task} classes each")

    for task_id in range(n_tasks):

        task_classes = classes[
            task_id * classes_per_task : (task_id + 1) * classes_per_task
        ]

        train_idx = [
            i for i, (_, y) in enumerate(train_dataset)
            if y in task_classes
        ]

        test_idx = [
            i for i, (_, y) in enumerate(test_dataset)
            if y in task_classes
        ]

        train_subset = SubsetDataset(train_dataset, train_idx)
        test_subset = SubsetDataset(test_dataset, test_idx)

        train_loader = DataLoader(
            train_subset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=4,
            pin_memory=True
        )

        test_loader = DataLoader(
            test_subset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=4,
            pin_memory=True
        )

        print(f"Task {task_id}: {len(task_classes)} classes")

        tasks.append((train_loader, test_loader))

    return tasks