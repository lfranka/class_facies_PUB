"""Download, integrity checks, statistics and sections of the F3 benchmark volumes.

All volumes are stored as (inline, crossline, depth) arrays, as in Alaudah et al. (2019).
"""

import zipfile
from pathlib import Path

import numpy as np
import requests

DOWNLOAD_CHUNK_BYTES = 1024 * 1024
DOWNLOAD_REPORT_BYTES = 100 * 1024 * 1024  # print progress every 100 MiB
REQUEST_TIMEOUT_SECONDS = 60
NORMALIZATION_DIGITS = 6  # rounding makes the saved statistics identical across machines

INLINE = "inline"
CROSSLINE = "crossline"
DIRECTIONS = (INLINE, CROSSLINE)


def download_file(url: str, destination: Path) -> Path:
    """Download a file in chunks; skip the download if the file already exists.

    Parameters
    ----------
    url : str
        Address of the file.
    destination : Path
        Local path of the downloaded file.

    Returns
    -------
    Path
        The local path.
    """
    destination = Path(destination)
    if destination.exists():
        print(f"Already downloaded: {destination}")
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial_path = destination.with_name(destination.name + ".part")

    downloaded_bytes = 0
    next_report = DOWNLOAD_REPORT_BYTES
    with requests.get(url, stream=True, timeout=REQUEST_TIMEOUT_SECONDS) as response:
        response.raise_for_status()
        total_bytes = int(response.headers.get("content-length", 0))
        with open(partial_path, "wb") as file:
            for chunk in response.iter_content(chunk_size=DOWNLOAD_CHUNK_BYTES):
                file.write(chunk)
                downloaded_bytes += len(chunk)
                if downloaded_bytes >= next_report:
                    print(f"  {downloaded_bytes / 1e6:7.0f} / {total_bytes / 1e6:.0f} MB")
                    next_report += DOWNLOAD_REPORT_BYTES

    # rename only after the transfer ends, so a broken download never looks complete
    partial_path.rename(destination)
    print(f"Downloaded {downloaded_bytes / 1e6:.0f} MB to {destination}")
    return destination


def extract_zip(zip_path: Path, destination: Path) -> list[Path]:
    """Extract a zip archive into a new folder; skip if the folder already exists.

    Parameters
    ----------
    zip_path : Path
        Archive to extract.
    destination : Path
        Folder that will receive the files. It must not exist yet.

    Returns
    -------
    list[Path]
        Paths of all extracted files.
    """
    destination = Path(destination)
    if destination.exists():
        print(f"Already extracted: {destination}")
    else:
        with zipfile.ZipFile(zip_path) as archive:
            # zipfile strips absolute paths and ".." from member names
            archive.extractall(destination)
        print(f"Extracted {zip_path} to {destination}")

    extracted_files = []
    for path in sorted(destination.rglob("*")):
        if path.is_file():
            extracted_files.append(path)
    return extracted_files


def load_volume(path: Path, dtype: type | None = None) -> np.ndarray:
    """Load a .npy volume into memory, optionally converting its type.

    Parameters
    ----------
    path : Path
        The .npy file.
    dtype : type or None
        Target type (e.g. ``np.float32``); None keeps the stored type.

    Returns
    -------
    np.ndarray
        Volume, shape (inline, crossline, depth).
    """
    # memory mapping avoids holding the float64 file and its float32 copy at once
    mapped_volume = np.load(path, mmap_mode="r")
    if dtype is None:
        return np.array(mapped_volume)
    return np.array(mapped_volume, dtype=dtype)


def check_volume_pair(seismic: np.ndarray, labels: np.ndarray,
                      expected_shape: tuple, n_classes: int) -> None:
    """Check that a seismic volume and its labels are complete and consistent.

    Raises ``ValueError`` with a clear message at the first failed check.

    Parameters
    ----------
    seismic : np.ndarray
        Seismic amplitudes, shape (inline, crossline, depth).
    labels : np.ndarray
        Facies labels, same shape.
    expected_shape : tuple
        Shape given in the benchmark description.
    n_classes : int
        Number of facies classes; labels must be 0 .. n_classes - 1.
    """
    if tuple(seismic.shape) != tuple(expected_shape):
        raise ValueError(f"Seismic shape {seismic.shape} differs from {expected_shape}.")
    if tuple(labels.shape) != tuple(expected_shape):
        raise ValueError(f"Label shape {labels.shape} differs from {expected_shape}.")
    if not np.issubdtype(seismic.dtype, np.floating):
        raise ValueError(f"Seismic type {seismic.dtype} is not floating point.")
    if labels.dtype != np.uint8:
        raise ValueError(f"Label type {labels.dtype} is not uint8.")
    if not np.all(np.isfinite(seismic)):
        raise ValueError("Seismic volume contains NaN or infinite values.")
    n_out_of_range = np.count_nonzero(labels >= n_classes)
    if n_out_of_range > 0:
        raise ValueError(f"{n_out_of_range} labels are outside 0..{n_classes - 1}.")
    label_counts = count_labels(labels, n_classes)
    for class_id in range(n_classes):
        if label_counts[class_id] == 0:
            raise ValueError(f"Class {class_id} never occurs in this volume.")


def count_labels(labels: np.ndarray, n_classes: int) -> np.ndarray:
    """Count the pixels of each class.

    Parameters
    ----------
    labels : np.ndarray
        Facies labels of any shape.
    n_classes : int
        Number of classes.

    Returns
    -------
    np.ndarray
        Pixel count per class, shape (n_classes,).
    """
    counts = np.zeros(n_classes, dtype=np.int64)
    for class_id in range(n_classes):
        counts[class_id] = np.count_nonzero(labels == class_id)
    return counts


def class_fraction_by_depth(labels: np.ndarray, n_classes: int) -> np.ndarray:
    """Fraction of each class at every depth sample.

    Shows how strongly depth alone determines the facies, which is what H1 is about.

    Parameters
    ----------
    labels : np.ndarray
        Facies labels, shape (inline, crossline, depth).
    n_classes : int
        Number of classes.

    Returns
    -------
    np.ndarray
        Fractions, shape (depth, n_classes); each row sums to 1.
    """
    n_traces = labels.shape[0] * labels.shape[1]
    fractions = np.zeros((labels.shape[2], n_classes))
    for class_id in range(n_classes):
        count_per_depth = np.count_nonzero(labels == class_id, axis=(0, 1))
        fractions[:, class_id] = count_per_depth / n_traces
    return fractions


def amplitude_statistics(seismic: np.ndarray) -> dict:
    """Summary statistics of the seismic amplitudes.

    Parameters
    ----------
    seismic : np.ndarray
        Seismic amplitudes of any shape.

    Returns
    -------
    dict
        Minimum, maximum, mean, standard deviation, 1st and 99th percentiles
        and 99th percentile of the absolute amplitude.
    """
    percentile_1, percentile_99 = np.percentile(seismic, [1, 99])
    return {
        "min": float(seismic.min()),
        "max": float(seismic.max()),
        "mean": float(seismic.mean(dtype=np.float64)),
        "std": float(seismic.std(dtype=np.float64)),
        "p1": float(percentile_1),
        "p99": float(percentile_99),
        "abs_p99": float(np.percentile(np.abs(seismic), 99)),
    }


def make_inline_block_split(n_inlines: int, val_fraction: float, gap: int, side: str) -> dict:
    """Split the training volume into train, gap and validation inline blocks.

    The validation block is a contiguous set of inlines at one edge of the
    volume, so training and validation share no pixel in either direction.
    The gap keeps nearly identical neighbouring sections out of both sets.

    Parameters
    ----------
    n_inlines : int
        Number of inlines in the training volume.
    val_fraction : float
        Fraction of inlines used for validation.
    gap : int
        Number of inlines left out between training and validation.
    side : str
        "high": validation at the highest inlines (training block stays next to test 1);
        "low": validation at the lowest inlines (between the training block and test 1).

    Returns
    -------
    dict
        Half-open index ranges [start, stop) for "train", "gap" and "val".
    """
    n_val = int(round(val_fraction * n_inlines))
    if side == "high":
        val_start = n_inlines - n_val
        gap_start = val_start - gap
        return {
            "train": [0, gap_start],
            "gap": [gap_start, val_start],
            "val": [val_start, n_inlines],
        }
    if side == "low":
        gap_stop = n_val + gap
        return {
            "train": [gap_stop, n_inlines],
            "gap": [n_val, gap_stop],
            "val": [0, n_val],
        }
    raise ValueError(f"Unknown side '{side}'; use 'high' or 'low'.")


def make_random_section_split(n_inlines: int, n_crosslines: int, val_fraction: float,
                              rng: np.random.Generator) -> dict:
    """Pick validation sections at random, ignoring their spatial neighbours.

    This is the naive random split, leaky on purpose: validation sections have
    nearly identical training neighbours, and every validation inline crosses the
    training crosslines. It is used only to measure how optimistic such a split is
    (course item 4).

    Parameters
    ----------
    n_inlines, n_crosslines : int
        Number of sections in each direction.
    val_fraction : float
        Fraction of the sections of each direction used for validation.
    rng : np.random.Generator
        Random number generator.

    Returns
    -------
    dict
        {"train": {direction: indices}, "val": {direction: indices}}, sorted lists.
    """
    split = {"train": {}, "val": {}}
    section_counts = {INLINE: n_inlines, CROSSLINE: n_crosslines}
    for direction in DIRECTIONS:
        shuffled = rng.permutation(section_counts[direction])
        n_val = int(round(val_fraction * section_counts[direction]))
        val_indices = []
        for index in shuffled[:n_val]:
            val_indices.append(int(index))
        train_indices = []
        for index in shuffled[n_val:]:
            train_indices.append(int(index))
        split["val"][direction] = sorted(val_indices)
        split["train"][direction] = sorted(train_indices)
    return split


def compute_normalization(seismic: np.ndarray) -> dict:
    """Mean and standard deviation for z-score normalization.

    Parameters
    ----------
    seismic : np.ndarray
        Seismic amplitudes of the training region only.

    Returns
    -------
    dict
        "mean" and "std", rounded to a fixed number of significant digits.
    """
    mean = float(seismic.mean(dtype=np.float64))
    std = float(seismic.std(dtype=np.float64))
    return {
        "mean": float(f"{mean:.{NORMALIZATION_DIGITS}g}"),
        "std": float(f"{std:.{NORMALIZATION_DIGITS}g}"),
    }


def get_section(volume: np.ndarray, direction: str, index: int) -> np.ndarray:
    """Extract one vertical section with depth on the first axis.

    Parameters
    ----------
    volume : np.ndarray
        Volume, shape (inline, crossline, depth).
    direction : str
        "inline" or "crossline".
    index : int
        Array index of the section along that direction.

    Returns
    -------
    np.ndarray
        Section, shape (depth, crossline) for an inline or (depth, inline) for a crossline.
    """
    if direction == INLINE:
        section = volume[index, :, :]
    elif direction == CROSSLINE:
        section = volume[:, index, :]
    else:
        raise ValueError(f"Unknown direction '{direction}'; use 'inline' or 'crossline'.")
    # transpose so depth is vertical, as in seismic displays
    return np.ascontiguousarray(section.T)


def spaced_subset(n_sections: int, n_selected: int, offset_fraction: float) -> list[int]:
    """Pick evenly spaced section indices, shifted inside the spacing by a fraction.

    Used for the label-budget experiment: the labeled inlines cover the whole training
    block, and a different ``offset_fraction`` per seed gives a different set of inlines
    with the same spacing.

    Parameters
    ----------
    n_sections : int
        Number of sections available (indices 0 to n_sections - 1).
    n_selected : int
        Number of sections to keep (1 to n_sections).
    offset_fraction : float
        Position inside each spacing interval, in [0, 1).

    Returns
    -------
    list[int]
        Sorted, distinct section indices.
    """
    if n_selected < 1 or n_selected > n_sections:
        raise ValueError(f"n_selected must be between 1 and {n_sections}, got {n_selected}.")
    spacing = n_sections / n_selected
    indices = []
    for position in range(n_selected):
        indices.append(int(np.floor(spacing * (position + offset_fraction))))
    return indices
