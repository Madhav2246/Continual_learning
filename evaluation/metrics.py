import numpy as np

def compute_metrics(acc_matrix):
    acc_matrix = np.array(acc_matrix)
    num_tasks = acc_matrix.shape[0]

    final_acc = acc_matrix[-1]
    avg_acc = np.mean(final_acc)

    bwt = np.mean([
        acc_matrix[-1][i] - acc_matrix[i][i]
        for i in range(num_tasks - 1)
    ]) if num_tasks > 1 else 0.0

    fwt = np.mean([
        acc_matrix[i-1][i] if i < acc_matrix.shape[1] else 0
        for i in range(1, num_tasks)
    ]) if num_tasks > 1 else 0.0

    return avg_acc, bwt, fwt