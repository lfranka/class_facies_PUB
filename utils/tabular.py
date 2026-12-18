"""Pixel tables for the classical models: sampling, feature matrices, predictions.

Each pixel becomes one row with the amplitude, the seven attributes and, optionally,
its depth sample. Volumes are (inline, crossline, depth).
"""

import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier

from utils.attributes import ATTRIBUTE_NAMES
from utils.data import class_fraction_by_depth, get_section

DEPTH_FEATURE = "depth"
PREDICTION_CHUNK = 500_000  # rows per prediction call, to bound memory
MODEL_COMPRESSION = 3  # joblib compression level for saved models


def feature_names(include_depth: bool) -> list[str]:
    """Names of the feature columns, in order.

    Parameters
    ----------
    include_depth : bool
        Append the depth sample as the last feature.

    Returns
    -------
    list[str]
        "amplitude", the attribute names and, optionally, "depth".
    """
    names = ["amplitude"]
    for name in ATTRIBUTE_NAMES:
        names.append(name)
    if include_depth:
        names.append(DEPTH_FEATURE)
    return names


def sample_pixel_positions(volume_shape: tuple, inline_range: list[int], n_pixels: int,
                           rng: np.random.Generator) -> tuple:
    """Draw distinct pixels uniformly at random inside a block of inlines.

    Uniform sampling keeps the class proportions of the block (no class weighting).

    Parameters
    ----------
    volume_shape : tuple
        (n_inlines, n_crosslines, n_depth) of the whole volume.
    inline_range : list[int]
        Half-open inline index range [start, stop).
    n_pixels : int
        Number of pixels to draw.
    rng : np.random.Generator
        Random number generator.

    Returns
    -------
    tuple
        (inline, crossline, depth) index arrays, in random order.
    """
    start, stop = inline_range
    block_shape = (stop - start, volume_shape[1], volume_shape[2])
    n_available = block_shape[0] * block_shape[1] * block_shape[2]
    flat_indices = rng.choice(n_available, size=n_pixels, replace=False)
    inline_index, crossline_index, depth_index = np.unravel_index(flat_indices, block_shape)
    return inline_index + start, crossline_index, depth_index


def sort_positions(positions: tuple) -> tuple:
    """Sort pixel positions in memory order, so reads from memory-mapped files are fast.

    Parameters
    ----------
    positions : tuple
        (inline, crossline, depth) index arrays.

    Returns
    -------
    tuple
        The same pixels, sorted by inline, then crossline, then depth.
    """
    order = np.lexsort((positions[2], positions[1], positions[0]))
    return positions[0][order], positions[1][order], positions[2][order]


def gather_features(seismic: np.ndarray, attribute_volumes: dict, positions: tuple,
                    include_depth: bool) -> np.ndarray:
    """Feature matrix of a set of pixels.

    Parameters
    ----------
    seismic : np.ndarray
        Amplitudes, shape (inline, crossline, depth).
    attribute_volumes : dict
        Attribute name -> volume with the same shape.
    positions : tuple
        (inline, crossline, depth) index arrays.
    include_depth : bool
        Append the depth sample as the last column.

    Returns
    -------
    np.ndarray
        Features, shape (n_pixels, n_features), float32.
    """
    columns = [np.asarray(seismic[positions], dtype=np.float32)]
    for name in ATTRIBUTE_NAMES:
        columns.append(np.asarray(attribute_volumes[name][positions], dtype=np.float32))
    if include_depth:
        columns.append(positions[2].astype(np.float32))
    return np.stack(columns, axis=1)


def block_features(seismic: np.ndarray, attribute_volumes: dict, inline_range: list[int],
                   include_depth: bool) -> np.ndarray:
    """Feature matrix of every pixel in a block of inlines, in volume order.

    Parameters
    ----------
    seismic : np.ndarray
        Amplitudes, shape (inline, crossline, depth).
    attribute_volumes : dict
        Attribute name -> volume with the same shape.
    inline_range : list[int]
        Half-open inline index range [start, stop).
    include_depth : bool
        Append the depth sample as the last column.

    Returns
    -------
    np.ndarray
        Features, shape (n_pixels, n_features), float32; rows follow
        ``volume[start:stop].reshape(-1)``.
    """
    start, stop = inline_range
    columns = [np.asarray(seismic[start:stop], dtype=np.float32).reshape(-1)]
    for name in ATTRIBUTE_NAMES:
        columns.append(np.asarray(attribute_volumes[name][start:stop], dtype=np.float32).reshape(-1))
    if include_depth:
        n_traces = (stop - start) * seismic.shape[1]
        depth = np.arange(seismic.shape[2], dtype=np.float32)
        columns.append(np.tile(depth, n_traces))
    return np.stack(columns, axis=1)


def section_features(seismic: np.ndarray, attribute_volumes: dict, direction: str, index: int,
                     include_depth: bool) -> np.ndarray:
    """Feature matrix of every pixel of one section, in (depth, width) order.

    Parameters
    ----------
    seismic : np.ndarray
        Amplitudes, shape (inline, crossline, depth).
    attribute_volumes : dict
        Attribute name -> volume with the same shape.
    direction : str
        "inline" or "crossline".
    index : int
        Section index along that direction.
    include_depth : bool
        Append the depth sample as the last column.

    Returns
    -------
    np.ndarray
        Features, shape (depth * width, n_features); reshape predictions to (depth, width).
    """
    amplitude = get_section(seismic, direction, index).astype(np.float32)
    columns = [amplitude.reshape(-1)]
    for name in ATTRIBUTE_NAMES:
        columns.append(get_section(attribute_volumes[name], direction, index).astype(np.float32).reshape(-1))
    if include_depth:
        n_depth, width = amplitude.shape
        columns.append(np.repeat(np.arange(n_depth, dtype=np.float32), width))
    return np.stack(columns, axis=1)


def depth_lookup_table(labels: np.ndarray, n_classes: int) -> np.ndarray:
    """Most frequent facies at each depth sample: the best classifier that sees only depth.

    Parameters
    ----------
    labels : np.ndarray
        Training labels, shape (inline, crossline, depth).
    n_classes : int
        Number of classes.

    Returns
    -------
    np.ndarray
        Predicted class per depth sample, shape (depth,).
    """
    fractions = class_fraction_by_depth(labels, n_classes)  # (depth, n_classes)
    return np.argmax(fractions, axis=1)


def predict_in_chunks(model, features: np.ndarray, chunk_size: int = PREDICTION_CHUNK) -> np.ndarray:
    """Predict class labels in chunks of rows, to limit memory use.

    Parameters
    ----------
    model : sklearn estimator
        Fitted classifier with a ``predict`` method.
    features : np.ndarray
        Shape (n_pixels, n_features).
    chunk_size : int
        Rows per call.

    Returns
    -------
    np.ndarray
        Predicted labels, shape (n_pixels,), uint8.
    """
    predictions = np.empty(features.shape[0], dtype=np.uint8)
    for start in range(0, features.shape[0], chunk_size):
        stop = start + chunk_size
        predictions[start:stop] = model.predict(features[start:stop])
    return predictions


def save_model(model, path: Path) -> None:
    """Save a fitted scikit-learn model; refuse to overwrite.

    Parameters
    ----------
    model : sklearn estimator
        Fitted model.
    path : Path
        Destination .joblib file.
    """
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"{path} already exists; models are never overwritten.")
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path, compress=MODEL_COMPRESSION)


def load_model(path: Path):
    """Load a model saved with ``save_model``.

    Parameters
    ----------
    path : Path
        The .joblib file.

    Returns
    -------
    sklearn estimator
        The fitted model.
    """
    return joblib.load(path)


def make_random_forest(n_trees: int, max_depth: int, min_samples_leaf: int, max_samples: float,
                       seed: int, n_jobs: int = -1) -> RandomForestClassifier:
    """Random Forest classifier without class weights (same as the networks).

    Parameters
    ----------
    n_trees : int
        Number of trees.
    max_depth : int
        Maximum tree depth.
    min_samples_leaf : int
        Minimum pixels per leaf (limits model size).
    max_samples : float
        Fraction of the training sample drawn for each tree.
    seed : int
        Random seed.
    n_jobs : int
        CPU cores used (-1 = all).

    Returns
    -------
    RandomForestClassifier
        Unfitted model.
    """
    return RandomForestClassifier(n_estimators=n_trees, max_depth=max_depth,
                                  min_samples_leaf=min_samples_leaf, max_samples=max_samples,
                                  n_jobs=n_jobs, random_state=seed)


def fit_or_load_model(model, features: np.ndarray, targets: np.ndarray, path: Path) -> tuple:
    """Load a saved model if it exists; otherwise fit it and save it (never overwrite).

    Parameters
    ----------
    model : sklearn estimator
        Unfitted model, used only when no saved file exists.
    features : np.ndarray
        Training features, shape (n_pixels, n_features).
    targets : np.ndarray
        Training labels, shape (n_pixels,).
    path : Path
        Saved-model file.

    Returns
    -------
    tuple
        (fitted model, fit time in seconds; NaN when loaded).
    """
    path = Path(path)
    if path.exists():
        print(f"{path} exists: loaded instead of fitted.")
        return load_model(path), float("nan")
    start_time = time.perf_counter()
    model.fit(features, targets)
    fit_seconds = time.perf_counter() - start_time
    save_model(model, path)
    print(f"Fitted in {fit_seconds:.0f} s and saved to {path}")
    return model, fit_seconds
