import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset


def get_split_mnist(n_tasks=5, batch_size=64):
    transform = transforms.ToTensor()

    train_dataset = datasets.MNIST(
        root="./data", train=True, download=True, transform=transform
    )
    test_dataset = datasets.MNIST(
        root="./data", train=False, download=True, transform=transform
    )

    tasks = []

    for task_id in range(n_tasks):
        digits = list(range(2 * task_id, 2 * task_id + 2))

        train_indices = [
            i for i, (_, y) in enumerate(train_dataset) if y in digits
        ]
        test_indices = [
            i for i, (_, y) in enumerate(test_dataset) if y in digits
        ]

        train_subset = Subset(train_dataset, train_indices)
        test_subset = Subset(test_dataset, test_indices)

        train_loader = DataLoader(
            train_subset, batch_size=batch_size, shuffle=True
        )
        test_loader = DataLoader(
            test_subset, batch_size=batch_size, shuffle=False
        )

        tasks.append((train_loader, test_loader))

    return tasks