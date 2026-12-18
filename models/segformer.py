"""SegFormer (Xie et al., 2021) for whole seismic sections, trained from scratch.

The network comes from Hugging Face ``transformers`` and is built from a
configuration only, so its weights are random: no ImageNet pre-training, which
keeps natural-image priors out of the U-Net x SegFormer comparison (H2).
"""

import torch
from torch import nn
from torch.nn import functional as F
from transformers import SegformerConfig, SegformerForSemanticSegmentation

from models.common import pad_to_multiple

SIZE_MULTIPLE = 32  # total stride of the four encoder stages (4 x 2 x 2 x 2)
OUTPUT_STRIDE = 4  # the decoder predicts at 1/4 of the input resolution
# Channel widths of the encoder stages; all other settings are the transformers defaults,
# which match the official MiT-B0/B1 encoders (depths 2-2-2-2, heads 1-2-5-8,
# reduction ratios 8-4-2-1, decoder width 256)
VARIANT_HIDDEN_SIZES = {
    "b0": [32, 64, 160, 256],
    "b1": [64, 128, 320, 512],
}
DECODER_HIDDEN_SIZE = 256


class SegFormer(nn.Module):
    """SegFormer with a one-channel input and full-resolution logits.

    Input: (batch, in_channels, depth, width) with any depth and width.
    Output: logits (batch, n_classes, depth, width), no softmax.
    The input is padded to a multiple of 32 (as the U-Net is padded to 16), the
    1/4-resolution logits are upsampled bilinearly and cropped back.
    """

    def __init__(self, in_channels: int = 1, n_classes: int = 6, variant: str = "b1"):
        """Build the network with random weights.

        Parameters
        ----------
        in_channels : int
            Number of input channels (1 for seismic amplitude).
        n_classes : int
            Number of facies classes.
        variant : str
            Encoder size: "b0" or "b1".
        """
        super().__init__()
        if variant not in VARIANT_HIDDEN_SIZES:
            raise ValueError(f"Unknown variant '{variant}'; use one of {list(VARIANT_HIDDEN_SIZES)}.")
        config = SegformerConfig(
            num_channels=in_channels,
            num_labels=n_classes,
            hidden_sizes=VARIANT_HIDDEN_SIZES[variant],
            decoder_hidden_size=DECODER_HIDDEN_SIZE,
        )
        self.network = SegformerForSemanticSegmentation(config)

    def forward(self, sections: torch.Tensor) -> torch.Tensor:
        """Predict facies logits for a batch of sections.

        Parameters
        ----------
        sections : torch.Tensor
            Shape (batch, in_channels, depth, width).

        Returns
        -------
        torch.Tensor
            Logits, shape (batch, n_classes, depth, width).
        """
        depth = sections.shape[-2]
        width = sections.shape[-1]
        padded = pad_to_multiple(sections, SIZE_MULTIPLE)
        low_resolution = self.network(pixel_values=padded).logits  # (batch, n_classes, depth'/4, width'/4)
        logits = F.interpolate(low_resolution, size=padded.shape[-2:], mode="bilinear", align_corners=False)
        # crop the padding: (batch, n_classes, depth, width)
        return logits[:, :, :depth, :width]
