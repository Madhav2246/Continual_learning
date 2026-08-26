import matplotlib.pyplot as plt
import numpy as np
import os

def plot_accuracy_matrix(acc_matrix, save_path=None):
    acc_matrix = np.array(acc_matrix)
    num_tasks = acc_matrix.shape[0]

    plt.figure(figsize=(8, 6))
    plt.imshow(acc_matrix, cmap="viridis", aspect='auto')
    plt.colorbar()

    plt.xlabel("Task")
    plt.ylabel("After Task")
    plt.title("Accuracy Matrix")

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path)

    plt.close()


def plot_avg_accuracy(acc_matrix, save_path=None):
    acc_matrix = np.array(acc_matrix)

    avg_acc = [
        np.mean(acc_matrix[i][:i+1])
        for i in range(len(acc_matrix))
    ]

    plt.figure(figsize=(8, 6))
    plt.plot(avg_acc, marker='o')

    plt.xlabel("Task")
    plt.ylabel("Average Accuracy")
    plt.title("Continual Learning Performance")

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path)

    plt.close()