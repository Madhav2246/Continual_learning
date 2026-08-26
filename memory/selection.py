import random
from collections import defaultdict


def balanced_selection(buffer, capacity):
    """
    buffer: dict with keys ['x', 'y', 'task_ids', optional 'logits']
    """

    x, y = buffer["x"], buffer["y"]

    # Group indices by class
    class_dict = defaultdict(list)
    for i, label in enumerate(y):
        class_dict[int(label)].append(i)

    num_classes = len(class_dict)
    samples_per_class = max(1, capacity // num_classes)

    selected_indices = []

    for cls in class_dict:
        indices = class_dict[cls]

        if len(indices) > samples_per_class:
            indices = random.sample(indices, samples_per_class)

        selected_indices.extend(indices)

    # Fill remaining randomly
    if len(selected_indices) < capacity:
        remaining = capacity - len(selected_indices)
        all_indices = list(range(len(x)))
        selected_indices.extend(random.sample(all_indices, remaining))

    # Trim
    selected_indices = selected_indices[:capacity]

    new_buffer = {
        "x": x[selected_indices],
        "y": y[selected_indices],
        "task_ids": buffer["task_ids"][selected_indices]
    }

    if "logits" in buffer:
        new_buffer["logits"] = buffer["logits"][selected_indices]

    return new_buffer