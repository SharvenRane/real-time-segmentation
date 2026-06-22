"""A small, fast semantic segmentation network.

The design follows the encoder, bottleneck, decoder pattern used by many real
time segmentation models. It keeps the channel counts low and relies on
depthwise separable convolutions so that a forward pass stays cheap on a CPU.
The output keeps the same spatial resolution as the input so that every pixel
gets a class score.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DepthwiseSeparableConv(nn.Module):
    """A depthwise convolution followed by a pointwise convolution.

    This factorisation is the workhorse of lightweight vision models. It gives
    a similar receptive field to a normal convolution at a fraction of the
    multiply add cost, which is what keeps the network fast.
    """

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.depthwise = nn.Conv2d(
            in_channels,
            in_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            groups=in_channels,
            bias=False,
        )
        self.pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)
        return self.act(x)


class FastSegNet(nn.Module):
    """A compact encoder decoder for semantic segmentation.

    Args:
        in_channels: number of channels in the input image, for example 3 for RGB.
        num_classes: number of segmentation classes the head should predict.
        base_channels: width of the first encoder stage. Larger values trade
            speed for capacity.

    The forward pass returns raw logits with shape
    (batch, num_classes, height, width), matching the input resolution.
    """

    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 2,
        base_channels: int = 16,
    ) -> None:
        super().__init__()
        if in_channels < 1:
            raise ValueError("in_channels must be a positive integer")
        if num_classes < 1:
            raise ValueError("num_classes must be a positive integer")

        self.in_channels = in_channels
        self.num_classes = num_classes

        c1 = base_channels
        c2 = base_channels * 2
        c3 = base_channels * 4

        # Stem keeps full resolution so small structures survive.
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, c1, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.ReLU(inplace=True),
        )

        # Encoder: two downsampling stages.
        self.enc1 = DepthwiseSeparableConv(c1, c2, stride=2)  # /2
        self.enc2 = DepthwiseSeparableConv(c2, c3, stride=2)  # /4

        # Bottleneck operates on the coarsest feature map.
        self.bottleneck = DepthwiseSeparableConv(c3, c3, stride=1)

        # Decoder: project back to the head width, upsampling happens in forward.
        self.dec1 = DepthwiseSeparableConv(c3, c2, stride=1)
        self.dec2 = DepthwiseSeparableConv(c2, c1, stride=1)

        self.classifier = nn.Conv2d(c1, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 4:
            raise ValueError(
                f"expected a 4D tensor (batch, channels, height, width), got {x.dim()}D"
            )
        if x.shape[1] != self.in_channels:
            raise ValueError(
                f"expected {self.in_channels} input channels, got {x.shape[1]}"
            )

        input_size = x.shape[-2:]

        x = self.stem(x)
        e1 = self.enc1(x)
        e2 = self.enc2(e1)

        b = self.bottleneck(e2)

        d = F.interpolate(b, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        d = self.dec1(d)
        d = F.interpolate(d, size=input_size, mode="bilinear", align_corners=False)
        d = self.dec2(d)

        return self.classifier(d)
