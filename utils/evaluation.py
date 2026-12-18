"""Whole-volume predictions of the trained networks and of the pixel classifiers.

Every function returns a label volume with the same layout as the data,
(inline, crossline, depth), so all models are scored on the same pixels.
"""

import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from models.segformer import SegFormer
from models.unet import UNet
from utils.data import CROSSLINE, INLINE, get_section
from utils.tabular import block_features, predict_in_chunks
from utils.train import load_checkpoint, predict_section


def build_network(model_name: str, model_size, n_classes: int) -> nn.Module:
    """Build an untrained network with the architecture stored in a checkpoint.

    Parameters
    ----------
    model_name : str
        "unet" or "segformer".
    model_size : int or str
        Base channels of the U-Net (e.g. 64) or SegFormer variant (e.g. "b1").
    n_classes : int
        Number of facies classes.

    Returns
    -------
    nn.Module
        Network with random weights.
    """
    if model_name == "unet":
        return UNet(in_channels=1, n_classes=n_classes, base_channels=model_size)
    if model_name == "segformer":
        return SegFormer(in_channels=1, n_classes=n_classes, variant=model_size)
    raise ValueError(f"Unknown model '{model_name}'; use 'unet' or 'segformer'.")


def load_network(checkpoint_path: Path, n_classes: int, device: torch.device) -> tuple[nn.Module, dict]:
    """Load a trained network and its training configuration.

    Parameters
    ----------
    checkpoint_path : Path
        Checkpoint written by the training notebooks.
    n_classes : int
        Number of facies classes.
    device : torch.device
        Device for the network.

    Returns
    -------
    tuple[nn.Module, dict]
        Network in evaluation mode and the checkpoint dictionary.
    """
    checkpoint = load_checkpoint(checkpoint_path, device)
    config = checkpoint["config"]
    model = build_network(config["model"], config["model_size"], n_classes)
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    model.eval()
    return model, checkpoint


def predict_network_volume(model: nn.Module, seismic: np.ndarray, normalization: dict,
                           direction: str, device: torch.device) -> tuple[np.ndarray, float]:
    """Predict every section of a volume along one direction.

    Parameters
    ----------
    model : nn.Module
        Trained network.
    seismic : np.ndarray
        Raw amplitudes, shape (inline, crossline, depth).
    normalization : dict
        "mean" and "std" of the training block.
    direction : str
        "inline" or "crossline".
    device : torch.device
        Device of the model.

    Returns
    -------
    tuple[np.ndarray, float]
        Predicted labels, shape (inline, crossline, depth), uint8, and the
        prediction time in seconds.
    """
    predictions = np.empty(seismic.shape, dtype=np.uint8)
    if direction == INLINE:
        n_sections = seismic.shape[0]
    elif direction == CROSSLINE:
        n_sections = seismic.shape[1]
    else:
        raise ValueError(f"Unknown direction '{direction}'; use 'inline' or 'crossline'.")
    start_time = time.time()
    for index in range(n_sections):
        section = get_section(seismic, direction, index)  # (depth, width)
        section = (section - normalization["mean"]) / normalization["std"]
        predicted = predict_section(model, section, device)  # (depth, width)
        if direction == INLINE:
            predictions[index, :, :] = predicted.T
        else:
            predictions[:, index, :] = predicted.T
    seconds = time.time() - start_time
    return predictions, seconds


def predict_pixel_model_volume(model, seismic: np.ndarray, attribute_volumes: dict,
                               include_depth: bool, chunk_inlines: int) -> np.ndarray:
    """Predict every pixel of a volume with a pixel classifier, a few inlines at a time.

    Parameters
    ----------
    model : sklearn estimator
        Fitted classifier.
    seismic : np.ndarray
        Amplitudes, shape (inline, crossline, depth).
    attribute_volumes : dict
        Attribute name -> volume with the same shape.
    include_depth : bool
        Whether the model was trained with the depth sample as last feature.
    chunk_inlines : int
        Inlines per chunk, to bound memory.

    Returns
    -------
    np.ndarray
        Predicted labels, shape (inline, crossline, depth), uint8.
    """
    predictions = np.empty(seismic.shape, dtype=np.uint8)
    n_inlines = seismic.shape[0]
    for start in range(0, n_inlines, chunk_inlines):
        stop = min(start + chunk_inlines, n_inlines)
        features = block_features(seismic, attribute_volumes, [start, stop], include_depth)
        chunk_predictions = predict_in_chunks(model, features)
        predictions[start:stop] = chunk_predictions.reshape(stop - start, seismic.shape[1], seismic.shape[2])
    return predictions


def predict_depth_only_volume(depth_table: np.ndarray, volume_shape: tuple) -> np.ndarray:
    """Depth-only prediction: the facies of the lookup table at each depth sample.

    Parameters
    ----------
    depth_table : np.ndarray
        Predicted class per depth sample, shape (depth,).
    volume_shape : tuple
        (n_inlines, n_crosslines, n_depth).

    Returns
    -------
    np.ndarray
        Predicted labels, shape volume_shape, uint8.
    """
    # every trace gets the same column of labels
    return np.broadcast_to(depth_table.astype(np.uint8), volume_shape).copy()
