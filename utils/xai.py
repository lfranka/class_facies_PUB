"""Explanation methods for the segmentation networks (notebook 11).

- Grad-CAM for segmentation (Selvaraju et al., 2017; Vinogradova et al., 2020): the score
  of a class is the sum of its logits over the pixels predicted as that class.
- SegFormer attention: the attention probabilities of every encoder block, from the eager
  attention of Hugging Face ``transformers``. Keys come from a spatially reduced grid
  (reduction ratios 8-4-2-1), so in every stage they sit on a 1/32-resolution grid.
"""

import numpy as np
import torch
from scipy.stats import spearmanr
from torch import nn
from torch.nn import functional as F

from models.common import pad_to_multiple
from models.segformer import SIZE_MULTIPLE as SEGFORMER_SIZE_MULTIPLE
from models.segformer import SegFormer
from models.unet import SIZE_MULTIPLE as UNET_SIZE_MULTIPLE
from models.unet import UNet

UNET_LAYER_STRIDES = {"bottleneck": 16}  # downsampling factor of the U-Net layers used for Grad-CAM
ENTROPY_FLOOR = 1e-12  # smallest probability inside the log of the attention entropy


def segformer_stage_strides(model: SegFormer) -> list[int]:
    """Downsampling factor of each SegFormer encoder stage.

    Parameters
    ----------
    model : SegFormer
        Network.

    Returns
    -------
    list[int]
        Cumulative strides, e.g. [4, 8, 16, 32].
    """
    strides = []
    total = 1
    for stride in model.network.config.strides:
        total *= stride
        strides.append(total)
    return strides


def forward_with_activations(model: nn.Module, sections: torch.Tensor, layer_name: str
                             ) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Run the network and keep the activations of one layer in the autograd graph.

    Parameters
    ----------
    model : nn.Module
        UNet or SegFormer.
    sections : torch.Tensor
        Input batch, shape (batch, 1, depth, width).
    layer_name : str
        U-Net: a key of ``UNET_LAYER_STRIDES`` (e.g. "bottleneck").
        SegFormer: "stage1" to "stage4", the output of an encoder stage.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor, int]
        Logits (batch, n_classes, depth, width), activations (batch, channels, h, w) of the
        padded input, and the stride of the layer.
    """
    if isinstance(model, UNet):
        stored = {}

        def keep_output(module, inputs, output):
            stored["activations"] = output

        handle = getattr(model, layer_name).register_forward_hook(keep_output)
        logits = model(sections)
        handle.remove()
        return logits, stored["activations"], UNET_LAYER_STRIDES[layer_name]
    if isinstance(model, SegFormer):
        stage_index = int(layer_name.replace("stage", "")) - 1
        depth = sections.shape[-2]
        width = sections.shape[-1]
        # same steps as SegFormer.forward, keeping the encoder outputs
        padded = pad_to_multiple(sections, SEGFORMER_SIZE_MULTIPLE)
        outputs = model.network(pixel_values=padded, output_hidden_states=True)
        logits = F.interpolate(outputs.logits, size=padded.shape[-2:], mode="bilinear", align_corners=False)
        activations = outputs.hidden_states[stage_index]  # (batch, channels, h, w)
        return logits[:, :, :depth, :width], activations, segformer_stage_strides(model)[stage_index]
    raise TypeError(f"Unsupported model type {type(model).__name__}.")


def gradcam_maps(model: nn.Module, section: np.ndarray, layer_name: str, n_classes: int,
                 device: torch.device, target_masks: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Grad-CAM map of every facies class for one section.

    Parameters
    ----------
    model : nn.Module
        Network in evaluation mode.
    section : np.ndarray
        Normalized section, shape (depth, width).
    layer_name : str
        Layer explained (see ``forward_with_activations``).
    n_classes : int
        Number of facies classes.
    device : torch.device
        Device of the model.
    target_masks : np.ndarray or None
        Pixels whose logits form the score of each class, shape (n_classes, depth, width),
        bool. None = the pixels the model itself predicts as that class. Passing the masks of
        another model explains the same output in both (randomization check).

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Predicted labels (depth, width) and maps (n_classes, depth, width) scaled to [0, 1]
        per class; NaN for a class with no target pixel.
    """
    model.eval()
    depth, width = section.shape
    section_tensor = torch.from_numpy(section.astype(np.float32))[None, None].to(device)  # (1, 1, depth, width)
    logits, activations, stride = forward_with_activations(model, section_tensor, layer_name)
    prediction = logits.argmax(dim=1)[0]  # (depth, width)
    maps = np.full((n_classes, depth, width), np.nan, dtype=np.float32)
    for class_index in range(n_classes):
        if target_masks is None:
            mask = prediction == class_index
        else:
            mask = torch.from_numpy(target_masks[class_index]).to(device)
        if not bool(mask.any()):
            continue
        score = logits[0, class_index][mask].sum()
        gradients = torch.autograd.grad(score, activations, retain_graph=True)[0]  # (1, channels, h, w)
        channel_weights = gradients.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((channel_weights * activations).sum(dim=1, keepdim=True))  # (1, 1, h, w)
        # the activations cover the padded input: upsample to its size, then crop the padding
        padded_size = (cam.shape[-2] * stride, cam.shape[-1] * stride)
        cam = F.interpolate(cam, size=padded_size, mode="bilinear", align_corners=False)[0, 0, :depth, :width]
        cam = cam.detach().cpu().numpy()
        if cam.max() > 0:
            cam = cam / cam.max()
        maps[class_index] = cam
    return prediction.cpu().numpy(), maps


def rank_correlation(first_map: np.ndarray, second_map: np.ndarray) -> float:
    """Spearman rank correlation between two maps (NaN if either is missing or constant).

    Parameters
    ----------
    first_map, second_map : np.ndarray
        Maps of the same shape.

    Returns
    -------
    float
        Correlation in [-1, 1].
    """
    if np.isnan(first_map).any() or np.isnan(second_map).any():
        return float("nan")
    if first_map.std() == 0 or second_map.std() == 0:
        return float("nan")
    return float(spearmanr(first_map.ravel(), second_map.ravel()).statistic)


def segformer_attentions(model: SegFormer, section: np.ndarray, device: torch.device) -> dict:
    """Attention probabilities of every SegFormer encoder block for one section.

    Parameters
    ----------
    model : SegFormer
        Network in evaluation mode (eager attention).
    section : np.ndarray
        Normalized section, shape (depth, width).
    device : torch.device
        Device of the model.

    Returns
    -------
    dict
        "attentions": list with one array per block, shape (heads, n_queries, n_keys);
        "block_stages": stage (1-4) of each block; "stage_strides": query stride per stage;
        "key_stride": stride of the key grid; "padded_shape": (depth', width') of the padded input.
    """
    model.eval()
    section_tensor = torch.from_numpy(section.astype(np.float32))[None, None].to(device)
    padded = pad_to_multiple(section_tensor, SEGFORMER_SIZE_MULTIPLE)
    with torch.no_grad():
        outputs = model.network.segformer(pixel_values=padded, output_attentions=True)
    attentions = []
    for attention in outputs.attentions:
        attentions.append(attention[0].cpu().numpy())  # (heads, n_queries, n_keys)
    config = model.network.config
    block_stages = []
    for stage_index in range(len(config.depths)):
        for block in range(config.depths[stage_index]):
            block_stages.append(stage_index + 1)
    stage_strides = segformer_stage_strides(model)
    key_stride = stage_strides[0] * config.sr_ratios[0]
    return {"attentions": attentions, "block_stages": block_stages, "stage_strides": stage_strides,
            "key_stride": key_stride, "padded_shape": tuple(padded.shape[-2:])}


def grid_centres(n_rows: int, n_columns: int, stride: int) -> tuple[np.ndarray, np.ndarray]:
    """Input-pixel coordinates of the cell centres of a downsampled grid, flattened row by row.

    Parameters
    ----------
    n_rows, n_columns : int
        Grid size.
    stride : int
        Input pixels per grid cell.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Depth (row) and lateral (column) coordinates, each of length n_rows * n_columns.
    """
    rows, columns = np.meshgrid(np.arange(n_rows), np.arange(n_columns), indexing="ij")
    depth_centres = (rows.ravel() + 0.5) * stride - 0.5
    lateral_centres = (columns.ravel() + 0.5) * stride - 0.5
    return depth_centres, lateral_centres


def attention_distances(attention: np.ndarray, query_stride: int, key_stride: int, padded_shape: tuple,
                        section_shape: tuple) -> dict:
    """Mean lateral and vertical distance between each query and the keys it attends to.

    Parameters
    ----------
    attention : np.ndarray
        Attention probabilities of one block, shape (heads, n_queries, n_keys).
    query_stride, key_stride : int
        Input pixels per query cell and per key cell.
    padded_shape : tuple
        (depth', width') of the padded input.
    section_shape : tuple
        (depth, width) of the section; queries centred in the padding are left out.

    Returns
    -------
    dict
        "lateral" (traces) and "vertical" (samples): attention-weighted mean distances,
        averaged over heads and queries; "uniform_lateral" and "uniform_vertical": the same
        with equal attention to every key (the reference of a fully global, unselective head);
        "entropy": entropy of each query's attention divided by its largest value, log(n_keys),
        averaged over heads and queries (1 = uniform, 0 = a single key).
    """
    query_depth, query_lateral = grid_centres(padded_shape[0] // query_stride, padded_shape[1] // query_stride,
                                              query_stride)
    key_depth, key_lateral = grid_centres(padded_shape[0] // key_stride, padded_shape[1] // key_stride, key_stride)
    inside = (query_depth < section_shape[0]) & (query_lateral < section_shape[1])
    mean_attention = attention.mean(axis=0)[inside]  # (queries inside, n_keys)
    lateral_distance = np.abs(query_lateral[inside, None] - key_lateral[None, :])  # (queries inside, n_keys)
    vertical_distance = np.abs(query_depth[inside, None] - key_depth[None, :])
    head_attention = attention[:, inside, :]  # (heads, queries inside, n_keys)
    # zero weights add nothing to the entropy; the floor only avoids log(0)
    entropy = -(head_attention * np.log(np.maximum(head_attention, ENTROPY_FLOOR))).sum(axis=2)
    return {
        "lateral": float((mean_attention * lateral_distance).sum(axis=1).mean()),
        "vertical": float((mean_attention * vertical_distance).sum(axis=1).mean()),
        "uniform_lateral": float(lateral_distance.mean()),
        "uniform_vertical": float(vertical_distance.mean()),
        "entropy": float(entropy.mean() / np.log(attention.shape[2])),
    }


def query_attention_map(attention: np.ndarray, query_stride: int, key_stride: int, padded_shape: tuple,
                        section_shape: tuple, query_depth: int, query_trace: int) -> np.ndarray:
    """Head-averaged attention of one query pixel over the section.

    Parameters
    ----------
    attention : np.ndarray
        Attention probabilities of one block, shape (heads, n_queries, n_keys).
    query_stride, key_stride : int
        Input pixels per query cell and per key cell.
    padded_shape : tuple
        (depth', width') of the padded input.
    section_shape : tuple
        (depth, width) of the section.
    query_depth, query_trace : int
        Array position of the query pixel in the section.

    Returns
    -------
    np.ndarray
        Attention weight of the key cell covering each pixel, shape section_shape
        (blocks of key_stride x key_stride pixels: the real resolution of the keys).
    """
    n_query_columns = padded_shape[1] // query_stride
    query_index = (query_depth // query_stride) * n_query_columns + query_trace // query_stride
    key_grid = attention.mean(axis=0)[query_index].reshape(padded_shape[0] // key_stride,
                                                            padded_shape[1] // key_stride)
    full = np.repeat(np.repeat(key_grid, key_stride, axis=0), key_stride, axis=1)  # (depth', width')
    return full[:section_shape[0], :section_shape[1]]


def unet_receptive_field(n_levels: int, kernel_size: int, convs_per_block: int) -> int:
    """Theoretical receptive field of the U-Net, in input pixels.

    Encoder: per level, a block of 3x3 convolutions and a 2x2 max pooling; bottleneck block;
    decoder: per level, a 2x2 transposed convolution with stride 2 (no growth) and a block.

    Parameters
    ----------
    n_levels : int
        Number of downsamplings.
    kernel_size : int
        Size of the convolution kernels.
    convs_per_block : int
        Convolutions per block.

    Returns
    -------
    int
        Width (and height) of the receptive field.
    """
    field = 1
    jump = 1  # input pixels between neighbouring features at the current level
    for level in range(n_levels):
        field += convs_per_block * (kernel_size - 1) * jump
        field += jump  # 2x2 pooling
        jump *= 2
    field += convs_per_block * (kernel_size - 1) * jump  # bottleneck
    for level in range(n_levels):
        jump //= 2
        field += convs_per_block * (kernel_size - 1) * jump
    return field


def section_probabilities(model: nn.Module, sections: np.ndarray, device: torch.device) -> np.ndarray:
    """Softmax probabilities of a batch of sections of the same size.

    Parameters
    ----------
    model : nn.Module
        Network in evaluation mode.
    sections : np.ndarray
        Normalized sections, shape (batch, depth, width).
    device : torch.device
        Device of the model.

    Returns
    -------
    np.ndarray
        Probabilities, shape (batch, n_classes, depth, width), float32.
    """
    model.eval()
    section_tensor = torch.from_numpy(sections.astype(np.float32))[:, None].to(device)  # (batch, 1, depth, width)
    with torch.no_grad():
        logits = model(section_tensor)
    return torch.softmax(logits.float(), dim=1).cpu().numpy()


def deletion_order(saliency: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Pixel order for a deletion test, from the most to the least salient pixel.

    Grad-CAM maps have large flat regions (zeros after the ReLU), so ties are broken at random.

    Parameters
    ----------
    saliency : np.ndarray
        Explanation map, shape (depth, width), values in [0, 1].
    rng : np.random.Generator
        Generator for the tie-breaking.

    Returns
    -------
    np.ndarray
        Flat pixel indices, most salient first.
    """
    # lexsort sorts by the last key first: saliency (descending), then a random key
    random_key = rng.random(saliency.size)
    return np.lexsort((random_key, -saliency.ravel()))


def delete_pixels(section: np.ndarray, order: np.ndarray, n_deleted: int, fill_value: float) -> np.ndarray:
    """Replace the first pixels of an order by a constant.

    Parameters
    ----------
    section : np.ndarray
        Normalized section, shape (depth, width).
    order : np.ndarray
        Flat pixel indices, first = deleted first.
    n_deleted : int
        Number of pixels to delete.
    fill_value : float
        Value of the deleted pixels (0 = training mean of the normalized amplitude).

    Returns
    -------
    np.ndarray
        Copy of the section with the pixels deleted.
    """
    deleted = section.copy().ravel()
    deleted[order[:n_deleted]] = fill_value
    return deleted.reshape(section.shape)


def curve_area(fractions: list[float], values: list[float]) -> float:
    """Mean height of a curve over its horizontal range (trapezoid rule).

    Parameters
    ----------
    fractions : list[float]
        Increasing horizontal positions (e.g. deleted fraction of the pixels).
    values : list[float]
        Curve values at those positions.

    Returns
    -------
    float
        Area under the curve divided by the horizontal range.
    """
    area = 0.0
    for position in range(1, len(fractions)):
        width = fractions[position] - fractions[position - 1]
        area += width * (values[position] + values[position - 1]) / 2
    return area / (fractions[-1] - fractions[0])
