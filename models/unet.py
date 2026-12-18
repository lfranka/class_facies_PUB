"""Standard U-Net (Ronneberger et al., 2015) for whole seismic sections.

Differences from the original paper, all common in current practice:
"same" 3x3 convolutions (output size = input size) and batch normalization.
"""

import torch
from torch import nn

from models.common import pad_to_multiple

N_LEVELS = 4  # number of 2x downsamplings in the encoder
SIZE_MULTIPLE = 2 ** N_LEVELS  # height and width must be multiples of 16 inside the network


class DoubleConv(nn.Module):
    """Two 3x3 convolutions, each followed by batch normalization and ReLU."""

    def __init__(self, in_channels: int, out_channels: int):
        """Build the block.

        Parameters
        ----------
        in_channels : int
            Number of input feature maps.
        out_channels : int
            Number of output feature maps.
        """
        super().__init__()
        # zero padding (padding=1) is kept on purpose: it lets CNNs encode
        # absolute position near borders, which H2 tests
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Apply the two convolutions.

        Parameters
        ----------
        features : torch.Tensor
            Shape (batch, in_channels, height, width).

        Returns
        -------
        torch.Tensor
            Shape (batch, out_channels, height, width).
        """
        return self.block(features)


class UpBlock(nn.Module):
    """Upsample by 2, concatenate the encoder skip connection, then DoubleConv."""

    def __init__(self, in_channels: int, out_channels: int):
        """Build the block.

        Parameters
        ----------
        in_channels : int
            Number of feature maps coming from the deeper level.
        out_channels : int
            Number of feature maps after the block (equal to the skip connection).
        """
        super().__init__()
        self.upsample = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)
        self.conv = DoubleConv(2 * out_channels, out_channels)

    def forward(self, features: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        """Upsample, merge with the skip connection and convolve.

        Parameters
        ----------
        features : torch.Tensor
            Deeper features, shape (batch, in_channels, height / 2, width / 2).
        skip : torch.Tensor
            Encoder features, shape (batch, out_channels, height, width).

        Returns
        -------
        torch.Tensor
            Shape (batch, out_channels, height, width).
        """
        upsampled = self.upsample(features)
        merged = torch.cat([skip, upsampled], dim=1)
        return self.conv(merged)


class UNet(nn.Module):
    """U-Net with four downsampling levels.

    Input: (batch, in_channels, depth, width) with any depth and width.
    Output: logits (batch, n_classes, depth, width), no softmax.
    The input is padded to a multiple of 16 and the output cropped back, so
    sections are never resized.
    """

    def __init__(self, in_channels: int = 1, n_classes: int = 6, base_channels: int = 64):
        """Build the network.

        Parameters
        ----------
        in_channels : int
            Number of input channels (1 for seismic amplitude).
        n_classes : int
            Number of facies classes.
        base_channels : int
            Feature maps at the first level; 64 is the standard U-Net.
        """
        super().__init__()
        width_1 = base_channels
        width_2 = 2 * base_channels
        width_3 = 4 * base_channels
        width_4 = 8 * base_channels
        width_bottom = 16 * base_channels

        self.encoder1 = DoubleConv(in_channels, width_1)
        self.encoder2 = DoubleConv(width_1, width_2)
        self.encoder3 = DoubleConv(width_2, width_3)
        self.encoder4 = DoubleConv(width_3, width_4)
        self.pool = nn.MaxPool2d(kernel_size=2)
        self.bottleneck = DoubleConv(width_4, width_bottom)

        self.decoder4 = UpBlock(width_bottom, width_4)
        self.decoder3 = UpBlock(width_4, width_3)
        self.decoder2 = UpBlock(width_3, width_2)
        self.decoder1 = UpBlock(width_2, width_1)
        self.head = nn.Conv2d(width_1, n_classes, kernel_size=1)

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

        features_1 = self.encoder1(padded)
        features_2 = self.encoder2(self.pool(features_1))
        features_3 = self.encoder3(self.pool(features_2))
        features_4 = self.encoder4(self.pool(features_3))
        bottom = self.bottleneck(self.pool(features_4))

        decoded = self.decoder4(bottom, features_4)
        decoded = self.decoder3(decoded, features_3)
        decoded = self.decoder2(decoded, features_2)
        decoded = self.decoder1(decoded, features_1)
        logits = self.head(decoded)
        # crop the padding added above: (batch, n_classes, depth, width)
        return logits[:, :, :depth, :width]


def count_parameters(model: nn.Module) -> int:
    """Count the trainable parameters of a model.

    Parameters
    ----------
    model : nn.Module
        Any PyTorch model.

    Returns
    -------
    int
        Number of trainable parameters.
    """
    total = 0
    for parameter in model.parameters():
        if parameter.requires_grad:
            total += parameter.numel()
    return total
