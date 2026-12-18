"""Segmentation metrics computed from an accumulated confusion matrix.

Rows of the confusion matrix are true classes, columns are predicted classes.
The metric set follows Alaudah et al. (2019): PA, CA, MCA, FWIU and mIoU,
plus precision, F1 per class and macro F1 required by the course.
"""

import numpy as np


def confusion_matrix(predicted: np.ndarray, target: np.ndarray, n_classes: int) -> np.ndarray:
    """Count (true class, predicted class) pairs.

    Parameters
    ----------
    predicted : np.ndarray
        Predicted labels of any shape.
    target : np.ndarray
        True labels, same shape.
    n_classes : int
        Number of classes.

    Returns
    -------
    np.ndarray
        Confusion matrix, shape (n_classes, n_classes), int64.
    """
    target_flat = target.reshape(-1).astype(np.int64)
    predicted_flat = predicted.reshape(-1).astype(np.int64)
    # each (true, predicted) pair maps to one bin of a flattened n_classes x n_classes grid
    pair_index = n_classes * target_flat + predicted_flat
    counts = np.bincount(pair_index, minlength=n_classes * n_classes)
    return counts.reshape(n_classes, n_classes)


def pixel_accuracy(matrix: np.ndarray) -> float:
    """Fraction of correctly classified pixels (PA).

    Parameters
    ----------
    matrix : np.ndarray
        Confusion matrix, shape (n_classes, n_classes).

    Returns
    -------
    float
        Pixel accuracy.
    """
    return float(np.trace(matrix) / matrix.sum())


def class_accuracy(matrix: np.ndarray) -> np.ndarray:
    """Accuracy of each class, i.e. recall (CA).

    Parameters
    ----------
    matrix : np.ndarray
        Confusion matrix, shape (n_classes, n_classes).

    Returns
    -------
    np.ndarray
        Accuracy per class, shape (n_classes,); NaN for classes absent from the target.
    """
    true_counts = matrix.sum(axis=1)
    accuracy = np.full(matrix.shape[0], np.nan)
    present = true_counts > 0
    accuracy[present] = np.diag(matrix)[present] / true_counts[present]
    return accuracy


def class_precision(matrix: np.ndarray) -> np.ndarray:
    """Precision of each class: correct pixels over pixels predicted as that class.

    Parameters
    ----------
    matrix : np.ndarray
        Confusion matrix, shape (n_classes, n_classes).

    Returns
    -------
    np.ndarray
        Precision per class, shape (n_classes,); NaN for classes never predicted.
    """
    predicted_counts = matrix.sum(axis=0)
    precision = np.full(matrix.shape[0], np.nan)
    predicted = predicted_counts > 0
    precision[predicted] = np.diag(matrix)[predicted] / predicted_counts[predicted]
    return precision


def class_f1(matrix: np.ndarray) -> np.ndarray:
    """F1 score of each class, the harmonic mean of precision and recall.

    A class absent from both target and prediction gets NaN; a class that is
    present but never correctly predicted gets 0.

    Parameters
    ----------
    matrix : np.ndarray
        Confusion matrix, shape (n_classes, n_classes).

    Returns
    -------
    np.ndarray
        F1 per class, shape (n_classes,).
    """
    true_positives = np.diag(matrix).astype(float)
    # F1 = 2 TP / (2 TP + FP + FN) avoids dividing by an undefined precision or recall
    denominator = matrix.sum(axis=0) + matrix.sum(axis=1)
    f1 = np.full(matrix.shape[0], np.nan)
    present = denominator > 0
    f1[present] = 2 * true_positives[present] / denominator[present]
    return f1


def macro_f1(matrix: np.ndarray) -> float:
    """Mean F1 over classes, giving rare facies the same weight as common ones.

    Parameters
    ----------
    matrix : np.ndarray
        Confusion matrix, shape (n_classes, n_classes).

    Returns
    -------
    float
        Macro F1, ignoring classes absent from both target and prediction.
    """
    return float(np.nanmean(class_f1(matrix)))


def mean_class_accuracy(matrix: np.ndarray) -> float:
    """Mean of the class accuracies (MCA).

    Parameters
    ----------
    matrix : np.ndarray
        Confusion matrix, shape (n_classes, n_classes).

    Returns
    -------
    float
        Mean class accuracy, ignoring absent classes.
    """
    return float(np.nanmean(class_accuracy(matrix)))


def iou_per_class(matrix: np.ndarray) -> np.ndarray:
    """Intersection over union of each class.

    Parameters
    ----------
    matrix : np.ndarray
        Confusion matrix, shape (n_classes, n_classes).

    Returns
    -------
    np.ndarray
        IoU per class, shape (n_classes,); NaN for classes absent from both target and prediction.
    """
    intersection = np.diag(matrix)
    union = matrix.sum(axis=1) + matrix.sum(axis=0) - intersection
    iou = np.full(matrix.shape[0], np.nan)
    present = union > 0
    iou[present] = intersection[present] / union[present]
    return iou


def mean_iou(matrix: np.ndarray) -> float:
    """Mean intersection over union (mIoU).

    Parameters
    ----------
    matrix : np.ndarray
        Confusion matrix, shape (n_classes, n_classes).

    Returns
    -------
    float
        mIoU, ignoring absent classes.
    """
    return float(np.nanmean(iou_per_class(matrix)))


def frequency_weighted_iou(matrix: np.ndarray) -> float:
    """IoU averaged with weights equal to the true class frequencies (FWIU).

    Parameters
    ----------
    matrix : np.ndarray
        Confusion matrix, shape (n_classes, n_classes).

    Returns
    -------
    float
        Frequency-weighted IoU.
    """
    frequency = matrix.sum(axis=1) / matrix.sum()
    iou = iou_per_class(matrix)
    present = ~np.isnan(iou)
    return float(np.sum(frequency[present] * iou[present]))


def summarize_metrics(matrix: np.ndarray, class_names: list[str]) -> dict:
    """Collect all metrics in one dictionary, ready for a table or a JSON file.

    Parameters
    ----------
    matrix : np.ndarray
        Confusion matrix, shape (n_classes, n_classes).
    class_names : list[str]
        Name of each class, in label order.

    Returns
    -------
    dict
        PA, MCA, FWIU, mIoU and macro F1, then accuracy (recall), precision,
        F1 and IoU of every class.
    """
    summary = {
        "PA": pixel_accuracy(matrix),
        "MCA": mean_class_accuracy(matrix),
        "FWIU": frequency_weighted_iou(matrix),
        "mIoU": mean_iou(matrix),
        "F1 macro": macro_f1(matrix),
    }
    accuracy = class_accuracy(matrix)
    precision = class_precision(matrix)
    f1 = class_f1(matrix)
    iou = iou_per_class(matrix)
    for class_id in range(len(class_names)):
        name = class_names[class_id]
        summary[f"CA {name}"] = float(accuracy[class_id])
        summary[f"Precision {name}"] = float(precision[class_id])
        summary[f"F1 {name}"] = float(f1[class_id])
        summary[f"IoU {name}"] = float(iou[class_id])
    return summary
