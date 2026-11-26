import numpy as np


def accuracy(y_true, y_pred):
    return float((np.asarray(y_true) == np.asarray(y_pred)).mean())


def confusion_matrix(y_true, y_pred, n=6):
    """C[j, k] = number of windows with true activity j predicted as k."""
    C = np.zeros((n, n), dtype=int)
    for t, p in zip(y_true, y_pred):
        C[t, p] += 1
    return C


def per_class_accuracy(C):
    """Takes the confusion matrix: C[j, j] / sum_k C[j, k]."""
    return np.diag(C) / C.sum(axis=1)