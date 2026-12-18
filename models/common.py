"""Pieces shared by the networks."""

import torch
from torch.nn import functional as F


def pad_to_multiple(sections: torch.Tensor, multiple: int) -> torch.Tensor:
    """Pad the bottom and right edges so height and width are multiples of ``multiple``.

    Both networks use the same reflection padding, so neither gets an extra
    artificial edge (relevant for the position cues tested in H1 and H2).
    Reflection needs each pad to be smaller than the input size.

    Parameters
    ----------
    sections : torch.Tensor
        Input batch, shape (batch, channels, depth, width).
    multiple : int
        Required multiple for depth and width.

    Returns
    -------
    torch.Tensor
        Padded batch, shape (batch, channels, depth', width').
    """
    height = sections.shape[-2]
    width = sections.shape[-1]
    pad_height = (multiple - height % multiple) % multiple
    pad_width = (multiple - width % multiple) % multiple
    if pad_height == 0 and pad_width == 0:
        return sections
    return F.pad(sections, (0, pad_width, 0, pad_height), mode="reflect")
