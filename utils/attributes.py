"""Seismic attributes for the classical baselines (Random Forest, logistic regression).

Trace attributes (Hilbert transform) are computed along depth; GLCM textures are
computed in a sliding window on inline sections. Volumes are (inline, crossline, depth).
"""

from pathlib import Path

import numpy as np
from numpy.lib.format import open_memmap
from scipy.ndimage import uniform_filter, uniform_filter1d
from scipy.signal import hilbert

NYQUIST_CYCLES_PER_SAMPLE = 0.5
# lateral and vertical neighbours, as (depth, width) offsets; textures are averaged over both
GLCM_OFFSETS = [(0, 1), (1, 0)]

ATTRIBUTE_NAMES = [
    "envelope",
    "cos_phase",
    "inst_frequency",
    "rms",
    "glcm_contrast",
    "glcm_homogeneity",
    "glcm_energy",
]


def trace_attributes(traces: np.ndarray, rms_window: int) -> dict:
    """Envelope, cosine of instantaneous phase, instantaneous frequency and RMS amplitude.

    Parameters
    ----------
    traces : np.ndarray
        Seismic traces with depth on the last axis, e.g. shape (crossline, depth).
    rms_window : int
        Length in samples of the RMS window.

    Returns
    -------
    dict
        Attribute name -> float32 array with the shape of ``traces``.
    """
    analytic = hilbert(traces, axis=-1)
    phase = np.angle(analytic)
    # frequency = phase derivative; unwrapping removes the 2*pi jumps first
    unwrapped_phase = np.unwrap(phase, axis=-1)
    frequency = np.gradient(unwrapped_phase, axis=-1) / (2 * np.pi)
    # near envelope minima the derivative can be negative or above Nyquist
    frequency = np.clip(frequency, 0.0, NYQUIST_CYCLES_PER_SAMPLE)
    mean_square = uniform_filter1d(traces ** 2, size=rms_window, axis=-1, mode="reflect")
    return {
        "envelope": np.abs(analytic).astype(np.float32),
        # the cosine avoids the artificial jump of the phase at +-pi
        "cos_phase": np.cos(phase).astype(np.float32),
        "inst_frequency": frequency.astype(np.float32),
        "rms": np.sqrt(mean_square).astype(np.float32),
    }


def quantize(section: np.ndarray, clip_value: float, n_levels: int) -> np.ndarray:
    """Map amplitudes to integer gray levels for the GLCM.

    Parameters
    ----------
    section : np.ndarray
        Amplitudes, any shape.
    clip_value : float
        Amplitudes are clipped to [-clip_value, clip_value] before quantization.
    n_levels : int
        Number of gray levels.

    Returns
    -------
    np.ndarray
        Gray levels 0 .. n_levels - 1, uint8, same shape.
    """
    clipped = np.clip(section, -clip_value, clip_value)
    levels = np.floor((clipped + clip_value) / (2 * clip_value) * n_levels)
    return np.clip(levels, 0, n_levels - 1).astype(np.uint8)


def glcm_textures(level_section: np.ndarray, n_levels: int, window: int) -> dict:
    """Local GLCM contrast, homogeneity and energy in a sliding square window.

    For every pixel, the co-occurrence probabilities of gray-level pairs inside the
    window are estimated with box filters, then the three textures are computed and
    averaged over a lateral and a vertical neighbour offset.

    Parameters
    ----------
    level_section : np.ndarray
        Gray levels from ``quantize``, shape (depth, width).
    n_levels : int
        Number of gray levels.
    window : int
        Side of the square window in samples.

    Returns
    -------
    dict
        "glcm_contrast", "glcm_homogeneity", "glcm_energy" -> float32, shape (depth, width).
    """
    height, width = level_section.shape
    levels = level_section.astype(np.int32)
    textures = {
        "glcm_contrast": np.zeros((height, width)),
        "glcm_homogeneity": np.zeros((height, width)),
        "glcm_energy": np.zeros((height, width)),
    }
    for depth_offset, width_offset in GLCM_OFFSETS:
        first = levels[:height - depth_offset, :width - width_offset]
        second = levels[depth_offset:, width_offset:]
        # repeat the last row/column so every pixel has a pair: (depth, width)
        pad = ((0, depth_offset), (0, width_offset))
        first = np.pad(first, pad, mode="edge")
        second = np.pad(second, pad, mode="edge")

        squared_difference = (first - second).astype(np.float64) ** 2
        textures["glcm_contrast"] += uniform_filter(squared_difference, size=window, mode="reflect")
        textures["glcm_homogeneity"] += uniform_filter(1.0 / (1.0 + squared_difference),
                                                       size=window, mode="reflect")

        # energy needs the full local histogram of pairs: one box filter per pair code
        pair_code = first * n_levels + second
        energy = np.zeros((height, width))
        for code in np.unique(pair_code):
            indicator = (pair_code == code).astype(np.float64)
            probability = uniform_filter(indicator, size=window, mode="reflect")
            energy += probability ** 2
        textures["glcm_energy"] += energy

    n_offsets = len(GLCM_OFFSETS)
    for name in textures:
        textures[name] = (textures[name] / n_offsets).astype(np.float32)
    return textures


def attribute_paths(attribute_dir: Path, volume_name: str) -> dict:
    """Paths of the attribute files of one volume.

    Parameters
    ----------
    attribute_dir : Path
        Folder of all attribute files.
    volume_name : str
        "train", "test1" or "test2".

    Returns
    -------
    dict
        Attribute name -> path ``<attribute_dir>/<volume_name>/<name>.npy``.
    """
    paths = {}
    for name in ATTRIBUTE_NAMES:
        paths[name] = Path(attribute_dir) / volume_name / f"{name}.npy"
    return paths


def compute_volume_attributes(seismic: np.ndarray, output_paths: dict, rms_window: int,
                              clip_value: float, n_levels: int, glcm_window: int) -> None:
    """Compute every attribute of a volume, inline by inline, straight to disk.

    Files are written under a temporary name and renamed only when complete, so an
    interrupted run never leaves a file that looks finished. If all files already
    exist, nothing is computed.

    Parameters
    ----------
    seismic : np.ndarray
        Amplitudes, shape (inline, crossline, depth).
    output_paths : dict
        Attribute name -> destination .npy path (from ``attribute_paths``).
    rms_window : int
        RMS window in samples.
    clip_value : float
        Clip value for the GLCM quantization.
    n_levels : int
        GLCM gray levels.
    glcm_window : int
        GLCM window side in samples.
    """
    all_exist = True
    for name in output_paths:
        if not output_paths[name].exists():
            all_exist = False
    if all_exist:
        print("Attributes already computed; skipped.")
        return

    temporary_paths = {}
    outputs = {}
    for name in output_paths:
        if output_paths[name].exists():
            raise FileExistsError(f"{output_paths[name]} exists but other attributes are missing; "
                                  "check the folder by hand.")
        output_paths[name].parent.mkdir(parents=True, exist_ok=True)
        temporary_paths[name] = output_paths[name].with_suffix(".part.npy")
        # memory-mapped output: the full volume never needs to fit in RAM
        outputs[name] = open_memmap(temporary_paths[name], mode="w+", dtype=np.float32,
                                    shape=seismic.shape)

    n_inlines = seismic.shape[0]
    for inline_index in range(n_inlines):
        traces = np.asarray(seismic[inline_index], dtype=np.float64)  # (crossline, depth)
        attributes = trace_attributes(traces, rms_window)
        # GLCM works on the displayed section: (depth, crossline)
        levels = quantize(traces.T, clip_value, n_levels)
        textures = glcm_textures(levels, n_levels, glcm_window)
        for name in textures:
            attributes[name] = textures[name].T
        for name in outputs:
            outputs[name][inline_index] = attributes[name]
        if (inline_index + 1) % 50 == 0 or inline_index + 1 == n_inlines:
            print(f"  inline {inline_index + 1}/{n_inlines}")

    for name in outputs:
        outputs[name].flush()
    # release the memory maps before renaming the files
    outputs.clear()
    for name in temporary_paths:
        temporary_paths[name].rename(output_paths[name])


def load_attribute_volumes(paths: dict) -> dict:
    """Open the attribute files of one volume as memory maps.

    Parameters
    ----------
    paths : dict
        Attribute name -> .npy path.

    Returns
    -------
    dict
        Attribute name -> read-only memory-mapped array (inline, crossline, depth).
    """
    volumes = {}
    for name in paths:
        volumes[name] = np.load(paths[name], mmap_mode="r")
    return volumes
