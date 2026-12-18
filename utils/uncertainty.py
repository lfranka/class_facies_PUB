"""Ensemble uncertainty: softmax probabilities, entropy, mutual information and calibration.

The members of an ensemble are networks of the same architecture trained with different
seeds (deep ensemble, Lakshminarayanan et al., 2017). For each pixel:
- predictive entropy H[mean_m p_m]: total uncertainty;
- expected entropy mean_m H[p_m]: the part each member already has on its own;
- mutual information = predictive entropy - expected entropy: disagreement between members.
Everything is accumulated section by section, so whole test volumes never sit in memory
as probabilities.
"""

import numpy as np
import torch
from torch import nn

from utils.metrics import mean_iou

PROBABILITY_FLOOR = 1e-12  # avoids log(0) in entropies and log-likelihoods


def entropy(probabilities: torch.Tensor, class_axis: int) -> torch.Tensor:
    """Shannon entropy in nats along the class axis.

    Parameters
    ----------
    probabilities : torch.Tensor
        Class probabilities that sum to 1 along ``class_axis``.
    class_axis : int
        Axis of the classes.

    Returns
    -------
    torch.Tensor
        Entropy, same shape as the input without the class axis.
    """
    log_probabilities = probabilities.clamp_min(PROBABILITY_FLOOR).log()
    return -(probabilities * log_probabilities).sum(dim=class_axis)


def ensemble_section(models: list[nn.Module], section: np.ndarray, label_section: np.ndarray,
                     device: torch.device) -> dict:
    """Run every member on one section and compute the per-pixel ensemble measures.

    Parameters
    ----------
    models : list[nn.Module]
        Ensemble members in evaluation mode, on ``device``.
    section : np.ndarray
        Normalized seismic section, shape (depth, width).
    label_section : np.ndarray
        True facies, shape (depth, width), used for the correctness and likelihood terms.
    device : torch.device
        Device of the members.

    Returns
    -------
    dict
        NumPy arrays: "prediction", "confidence", "true_probability", "predictive_entropy",
        "expected_entropy", "mutual_information" with shape (depth, width), and
        "member_prediction", "member_confidence", "member_true_probability" with shape
        (n_members, depth, width).
    """
    section_tensor = torch.from_numpy(section.astype(np.float32))
    section_tensor = section_tensor.unsqueeze(0).unsqueeze(0).to(device)  # (1, 1, depth, width)
    member_probabilities = []
    with torch.no_grad():
        for model in models:
            logits = model(section_tensor)  # (1, n_classes, depth, width)
            member_probabilities.append(torch.softmax(logits.float(), dim=1)[0])
    member_probabilities = torch.stack(member_probabilities)  # (n_members, n_classes, depth, width)
    n_members = member_probabilities.shape[0]

    mean_probabilities = member_probabilities.mean(dim=0)  # (n_classes, depth, width)
    predictive_entropy = entropy(mean_probabilities, class_axis=0)
    expected_entropy = entropy(member_probabilities, class_axis=1).mean(dim=0)
    # never negative in exact arithmetic; clamp the round-off
    mutual_information = (predictive_entropy - expected_entropy).clamp_min(0.0)

    labels = torch.from_numpy(label_section.astype(np.int64)).to(device)  # (depth, width)
    confidence, prediction = mean_probabilities.max(dim=0)
    true_probability = mean_probabilities.gather(0, labels.unsqueeze(0))[0]
    member_confidence, member_prediction = member_probabilities.max(dim=1)
    member_labels = labels.unsqueeze(0).unsqueeze(0).expand(n_members, 1, -1, -1)
    member_true_probability = member_probabilities.gather(1, member_labels)[:, 0]

    result = {
        "prediction": prediction.to(torch.uint8),
        "confidence": confidence,
        "true_probability": true_probability,
        "predictive_entropy": predictive_entropy,
        "expected_entropy": expected_entropy,
        "mutual_information": mutual_information,
        "member_prediction": member_prediction.to(torch.uint8),
        "member_confidence": member_confidence,
        "member_true_probability": member_true_probability,
    }
    for key in result:
        result[key] = result[key].cpu().numpy()
    return result


def vertical_distance_to_contact(label_section: np.ndarray) -> np.ndarray:
    """Distance in samples from each pixel to the nearest facies contact of its own trace.

    A contact lies between two vertically adjacent samples with different facies; both
    samples get distance 0. Traces without a contact get infinity.

    Parameters
    ----------
    label_section : np.ndarray
        True facies, shape (depth, width).

    Returns
    -------
    np.ndarray
        Distance in samples, shape (depth, width), float.
    """
    n_depth, n_traces = label_section.shape
    change = label_section[1:, :] != label_section[:-1, :]  # (depth - 1, width)
    is_contact = np.zeros((n_depth, n_traces), dtype=bool)
    is_contact[1:, :] = is_contact[1:, :] | change
    is_contact[:-1, :] = is_contact[:-1, :] | change

    sample_index = np.repeat(np.arange(n_depth, dtype=float)[:, np.newaxis], n_traces, axis=1)
    # nearest contact at or above each sample: running maximum of the contact positions
    contact_above = np.where(is_contact, sample_index, -np.inf)
    contact_above = np.maximum.accumulate(contact_above, axis=0)
    # nearest contact at or below: the same running maximum on the flipped trace
    contact_below = np.where(is_contact, sample_index, np.inf)
    contact_below = np.flip(np.minimum.accumulate(np.flip(contact_below, axis=0), axis=0), axis=0)
    return np.minimum(sample_index - contact_above, contact_below - sample_index)


def empty_calibration_counts(n_bins: int) -> dict:
    """Counters for a reliability diagram, ECE and negative log-likelihood.

    Parameters
    ----------
    n_bins : int
        Number of equal-width confidence bins in [0, 1].

    Returns
    -------
    dict
        "count", "confidence_sum", "correct_sum" per bin, "nll_sum" and "n_pixels".
    """
    return {
        "count": np.zeros(n_bins, dtype=np.int64),
        "confidence_sum": np.zeros(n_bins),
        "correct_sum": np.zeros(n_bins),
        "nll_sum": np.zeros(1),
        "n_pixels": np.zeros(1, dtype=np.int64),
    }


def update_calibration_counts(counts: dict, confidence: np.ndarray, correct: np.ndarray,
                              true_probability: np.ndarray) -> None:
    """Add the pixels of one section to the calibration counters (in place).

    Parameters
    ----------
    counts : dict
        Counters from ``empty_calibration_counts``.
    confidence : np.ndarray
        Probability of the predicted class, any shape.
    correct : np.ndarray
        True where the prediction is right, same shape.
    true_probability : np.ndarray
        Probability given to the true class, same shape.
    """
    n_bins = len(counts["count"])
    confidence = confidence.reshape(-1).astype(np.float64)
    correct = correct.reshape(-1).astype(np.float64)
    bins = np.minimum((confidence * n_bins).astype(np.int64), n_bins - 1)
    counts["count"] += np.bincount(bins, minlength=n_bins)
    counts["confidence_sum"] += np.bincount(bins, weights=confidence, minlength=n_bins)
    counts["correct_sum"] += np.bincount(bins, weights=correct, minlength=n_bins)
    log_likelihood = np.log(np.maximum(true_probability.reshape(-1).astype(np.float64), PROBABILITY_FLOOR))
    counts["nll_sum"] += -log_likelihood.sum()
    counts["n_pixels"] += confidence.size


def expected_calibration_error(counts: dict) -> float:
    """Expected calibration error (Guo et al., 2017) from the calibration counters.

    Parameters
    ----------
    counts : dict
        Counters from ``empty_calibration_counts``.

    Returns
    -------
    float
        Pixel-weighted mean of |accuracy - confidence| over the bins.
    """
    filled = counts["count"] > 0
    bin_counts = counts["count"][filled]
    accuracy = counts["correct_sum"][filled] / bin_counts
    mean_confidence = counts["confidence_sum"][filled] / bin_counts
    return float(np.sum(bin_counts / bin_counts.sum() * np.abs(accuracy - mean_confidence)))


def reliability_curve(counts: dict) -> dict:
    """Mean confidence, accuracy and pixel fraction of every non-empty bin.

    Parameters
    ----------
    counts : dict
        Counters from ``empty_calibration_counts``.

    Returns
    -------
    dict
        "confidence", "accuracy" and "fraction", one value per non-empty bin.
    """
    filled = counts["count"] > 0
    bin_counts = counts["count"][filled]
    return {
        "confidence": counts["confidence_sum"][filled] / bin_counts,
        "accuracy": counts["correct_sum"][filled] / bin_counts,
        "fraction": bin_counts / bin_counts.sum(),
    }


def mean_negative_log_likelihood(counts: dict) -> float:
    """Mean negative log-likelihood of the true class, in nats.

    Parameters
    ----------
    counts : dict
        Counters from ``empty_calibration_counts``.

    Returns
    -------
    float
        NLL per pixel.
    """
    return float(counts["nll_sum"][0] / counts["n_pixels"][0])


def update_histogram(histogram: np.ndarray, values: np.ndarray, max_value: float) -> None:
    """Add values to a fixed-range histogram (in place); values above the range go to the last bin.

    Parameters
    ----------
    histogram : np.ndarray
        Counts, shape (n_bins,).
    values : np.ndarray
        Values in [0, max_value], any shape.
    max_value : float
        Upper end of the histogram range.
    """
    n_bins = len(histogram)
    bins = np.minimum((values.reshape(-1) / max_value * n_bins).astype(np.int64), n_bins - 1)
    histogram += np.bincount(bins, minlength=n_bins)


def auroc_from_histograms(error_histogram: np.ndarray, correct_histogram: np.ndarray) -> float:
    """Area under the ROC curve of an uncertainty score used to flag wrong pixels.

    Equals the probability that a random wrong pixel is more uncertain than a random correct
    pixel (pixels in the same histogram bin count one half).

    Parameters
    ----------
    error_histogram, correct_histogram : np.ndarray
        Histograms of the score for wrong and correct pixels, same bins.

    Returns
    -------
    float
        AUROC in [0, 1]; 0.5 means no separation.
    """
    error_histogram = error_histogram.astype(np.float64)
    correct_histogram = correct_histogram.astype(np.float64)
    correct_in_lower_bins = np.cumsum(correct_histogram) - correct_histogram
    pairs_won = np.sum(error_histogram * (correct_in_lower_bins + 0.5 * correct_histogram))
    return float(pairs_won / (error_histogram.sum() * correct_histogram.sum()))


def empty_accumulators(n_members: int, n_classes: int, n_calibration_bins: int,
                       n_histogram_bins: int, max_contact_distance: int) -> dict:
    """All counters of one ensemble on one set of sections.

    Parameters
    ----------
    n_members : int
        Number of ensemble members.
    n_classes : int
        Number of facies.
    n_calibration_bins : int
        Confidence bins of the reliability diagram.
    n_histogram_bins : int
        Bins of the entropy and mutual-information histograms (for the AUROC).
    max_contact_distance : int
        Distances to the nearest contact are binned 0, 1, ..., max (the last bin holds
        everything at max or farther).

    Returns
    -------
    dict
        Counters; every leaf is a NumPy array, so two accumulators can be added.
    """
    member_calibration = []
    for member_index in range(n_members):
        member_calibration.append(empty_calibration_counts(n_calibration_bins))
    n_distance_bins = max_contact_distance + 1
    return {
        "ensemble_confusion": np.zeros((n_classes, n_classes), dtype=np.int64),
        "member_confusion": np.zeros((n_members, n_classes, n_classes), dtype=np.int64),
        "ensemble_calibration": empty_calibration_counts(n_calibration_bins),
        "member_calibration": member_calibration,
        "entropy_histogram": {"error": np.zeros(n_histogram_bins, dtype=np.int64),
                              "correct": np.zeros(n_histogram_bins, dtype=np.int64)},
        "mutual_information_histogram": {"error": np.zeros(n_histogram_bins, dtype=np.int64),
                                         "correct": np.zeros(n_histogram_bins, dtype=np.int64)},
        "by_contact_distance": {"count": np.zeros(n_distance_bins, dtype=np.int64),
                                "entropy_sum": np.zeros(n_distance_bins),
                                "mutual_information_sum": np.zeros(n_distance_bins),
                                "error_count": np.zeros(n_distance_bins, dtype=np.int64)},
        "by_facies": {"count": np.zeros(n_classes, dtype=np.int64),
                      "entropy_sum": np.zeros(n_classes),
                      "mutual_information_sum": np.zeros(n_classes),
                      "error_count": np.zeros(n_classes, dtype=np.int64)},
        "totals": {"n_pixels": np.zeros(1, dtype=np.int64), "entropy_sum": np.zeros(1),
                   "expected_entropy_sum": np.zeros(1), "mutual_information_sum": np.zeros(1)},
    }


def bin_sums(bins: np.ndarray, n_bins: int, values: np.ndarray) -> np.ndarray:
    """Sum of ``values`` in each bin.

    Parameters
    ----------
    bins : np.ndarray
        Bin index of every pixel, flat, int.
    n_bins : int
        Number of bins.
    values : np.ndarray
        Value of every pixel, same size.

    Returns
    -------
    np.ndarray
        Sums, shape (n_bins,).
    """
    return np.bincount(bins, weights=values.reshape(-1).astype(np.float64), minlength=n_bins)


def update_accumulators(accumulators: dict, result: dict, label_section: np.ndarray,
                        contact_distance: np.ndarray, max_measure: float) -> None:
    """Add one section to the counters of an ensemble (in place).

    Parameters
    ----------
    accumulators : dict
        Counters from ``empty_accumulators``.
    result : dict
        Output of ``ensemble_section`` for this section.
    label_section : np.ndarray
        True facies, shape (depth, width).
    contact_distance : np.ndarray
        Output of ``vertical_distance_to_contact``, same shape.
    max_measure : float
        Upper end of the entropy and mutual-information histograms (log of n_classes).
    """
    n_classes = accumulators["ensemble_confusion"].shape[0]
    labels = label_section.astype(np.int64)
    correct = result["prediction"] == labels
    error = ~correct

    # segmentation scores of the ensemble and of each member
    pair_index = n_classes * labels.reshape(-1) + result["prediction"].reshape(-1).astype(np.int64)
    accumulators["ensemble_confusion"] += np.bincount(pair_index, minlength=n_classes ** 2).reshape(n_classes, n_classes)
    n_members = result["member_prediction"].shape[0]
    for member_index in range(n_members):
        member_prediction = result["member_prediction"][member_index].astype(np.int64)
        pair_index = n_classes * labels.reshape(-1) + member_prediction.reshape(-1)
        member_matrix = np.bincount(pair_index, minlength=n_classes ** 2).reshape(n_classes, n_classes)
        accumulators["member_confusion"][member_index] += member_matrix
        update_calibration_counts(accumulators["member_calibration"][member_index],
                                  result["member_confidence"][member_index], member_prediction == labels,
                                  result["member_true_probability"][member_index])

    # calibration of the ensemble
    update_calibration_counts(accumulators["ensemble_calibration"], result["confidence"], correct,
                              result["true_probability"])

    # how well each uncertainty measure separates wrong from right pixels
    entropy_values = result["predictive_entropy"]
    mutual_information = result["mutual_information"]
    update_histogram(accumulators["entropy_histogram"]["error"], entropy_values[error], max_measure)
    update_histogram(accumulators["entropy_histogram"]["correct"], entropy_values[correct], max_measure)
    update_histogram(accumulators["mutual_information_histogram"]["error"], mutual_information[error], max_measure)
    update_histogram(accumulators["mutual_information_histogram"]["correct"], mutual_information[correct], max_measure)

    # uncertainty and error rate by distance to the nearest true contact, and by true facies
    groups = {}
    max_distance = len(accumulators["by_contact_distance"]["count"]) - 1
    groups["by_contact_distance"] = np.minimum(contact_distance, max_distance).astype(np.int64).reshape(-1)
    groups["by_facies"] = labels.reshape(-1)
    for group_name in groups:
        bins = groups[group_name]
        target = accumulators[group_name]
        n_bins = len(target["count"])
        target["count"] += np.bincount(bins, minlength=n_bins)
        target["entropy_sum"] += bin_sums(bins, n_bins, entropy_values)
        target["mutual_information_sum"] += bin_sums(bins, n_bins, mutual_information)
        target["error_count"] += np.bincount(bins, weights=error.reshape(-1).astype(np.float64),
                                             minlength=n_bins).astype(np.int64)

    totals = accumulators["totals"]
    totals["n_pixels"] += labels.size
    totals["entropy_sum"] += entropy_values.astype(np.float64).sum()
    totals["expected_entropy_sum"] += result["expected_entropy"].astype(np.float64).sum()
    totals["mutual_information_sum"] += mutual_information.astype(np.float64).sum()


def add_accumulators(first: dict, second: dict) -> dict:
    """Sum two accumulators with the same structure (e.g. inlines and crosslines).

    Parameters
    ----------
    first, second : dict
        Outputs of ``empty_accumulators`` after some updates.

    Returns
    -------
    dict
        New accumulator; the inputs are not changed.
    """
    total = {}
    for key in first:
        if isinstance(first[key], dict):
            total[key] = add_accumulators(first[key], second[key])
        elif isinstance(first[key], list):
            total[key] = []
            for position in range(len(first[key])):
                total[key].append(add_accumulators(first[key][position], second[key][position]))
        else:
            total[key] = first[key] + second[key]
    return total


def summarize_accumulators(accumulators: dict) -> dict:
    """Scalar scores of an ensemble and of its members.

    Parameters
    ----------
    accumulators : dict
        Counters from ``empty_accumulators`` after the updates.

    Returns
    -------
    dict
        mIoU, ECE and NLL of the ensemble and mean over members (mIoU also its spread over
        members), mean entropies and mutual information (nats), error rate and the AUROC of
        each uncertainty measure for flagging wrong pixels.
    """
    member_miou = []
    for member_matrix in accumulators["member_confusion"]:
        member_miou.append(mean_iou(member_matrix))
    member_ece = []
    member_nll = []
    for member_counts in accumulators["member_calibration"]:
        member_ece.append(expected_calibration_error(member_counts))
        member_nll.append(mean_negative_log_likelihood(member_counts))
    totals = accumulators["totals"]
    n_pixels = float(totals["n_pixels"][0])
    ensemble_matrix = accumulators["ensemble_confusion"]
    return {
        "n_members": len(member_miou),
        "ensemble mIoU": mean_iou(ensemble_matrix),
        "member mIoU mean": float(np.mean(member_miou)),
        "member mIoU std": float(np.std(member_miou, ddof=1)) if len(member_miou) > 1 else float("nan"),
        "ensemble ECE": expected_calibration_error(accumulators["ensemble_calibration"]),
        "member ECE mean": float(np.mean(member_ece)),
        "ensemble NLL": mean_negative_log_likelihood(accumulators["ensemble_calibration"]),
        "member NLL mean": float(np.mean(member_nll)),
        "error rate": 1.0 - float(np.trace(ensemble_matrix) / ensemble_matrix.sum()),
        "mean entropy": float(totals["entropy_sum"][0] / n_pixels),
        "mean expected entropy": float(totals["expected_entropy_sum"][0] / n_pixels),
        "mean mutual information": float(totals["mutual_information_sum"][0] / n_pixels),
        "entropy AUROC": auroc_from_histograms(accumulators["entropy_histogram"]["error"],
                                               accumulators["entropy_histogram"]["correct"]),
        "mutual information AUROC": auroc_from_histograms(accumulators["mutual_information_histogram"]["error"],
                                                          accumulators["mutual_information_histogram"]["correct"]),
    }
