import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset


def get_cifar100_class_incremental(n_tasks=10, batch_size=128):

    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),   # 🔥 HUGE BOOST
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
    ])

    transform_test = transforms.Compose([
        transforms.ToTensor(),
    ])

    train_dataset = datasets.CIFAR100(
        root="./data",
        train=True,
        download=True,
        transform=transform_train
    )

    test_dataset = datasets.CIFAR100(
        root="./data",
        train=False,
        download=True,
        transform=transform_test
    )

    classes_per_task = 100 // n_tasks

    task_loaders = []

    for task in range(n_tasks):

        cls_start = task * classes_per_task
        cls_end = (task + 1) * classes_per_task

        train_indices = [
            i for i, (_, y) in enumerate(train_dataset)
            if cls_start <= y < cls_end
        ]

        test_indices = [
            i for i, (_, y) in enumerate(test_dataset)
            if cls_start <= y < cls_end
        ]

        train_subset = Subset(train_dataset, train_indices)
        test_subset = Subset(test_dataset, test_indices)

        train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True)
        test_loader = DataLoader(test_subset, batch_size=batch_size, shuffle=False)

        task_loaders.append((train_loader, test_loader))

    return task_loaders