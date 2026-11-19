import numpy as np
from sklearn.metrics import accuracy_score


def group_accuracies(y_true, predictions, groups):
    y_true = np.asarray(y_true)
    predictions = np.asarray(predictions)
    groups = np.asarray(groups)

    return {
        str(int(g)): float(accuracy_score(y_true[groups == g], predictions[groups == g]))
        for g in sorted(np.unique(groups))
        if np.any(groups == g)
    }


def worst_group_accuracy(group_scores):
    return float(min(group_scores.values())) if group_scores else 0.0
