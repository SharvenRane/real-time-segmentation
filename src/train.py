"""Training helpers for the segmentation network.

Everything here works on synthetic data so the code stays runnable without any
external dataset. The synthetic masks carry a learnable signal: the target
class of each pixel is tied to the input pixel values, so a healthy training
step should be able to drive the loss down.
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn


def make_synthetic_batch(
    batch_size: int = 4,
    in_channels: int = 3,
    num_classes: int = 2,
    size: int = 64,
    seed: int | None = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build a batch of images and integer segmentation masks.

    The mask of each pixel is decided by thresholding the mean intensity of the
    image at that pixel. This gives a deterministic relationship between input
    and target so a model has something real to learn.

    Returns:
        images of shape (batch, in_channels, size, size) and masks of shape
        (batch, size, size) holding class indices in [0, num_classes).
    """
    if num_classes < 2:
        raise ValueError("num_classes must be at least 2 for a segmentation task")

    generator = None
    if seed is not None:
        generator = torch.Generator().manual_seed(seed)

    images = torch.randn(batch_size, in_channels, size, size, generator=generator)

    # Per pixel intensity drives the class boundary.
    intensity = images.mean(dim=1)  # (batch, size, size)
    quantiles = torch.linspace(0.0, 1.0, num_classes + 1)[1:-1]
    thresholds = torch.quantile(intensity.reshape(batch_size, -1), quantiles, dim=1)
    # thresholds shape: (num_classes - 1, batch)

    masks = torch.zeros(batch_size, size, size, dtype=torch.long)
    for b in range(batch_size):
        for t in thresholds[:, b]:
            masks[b] += (intensity[b] > t).long()

    return images, masks


def train_step(
    model: nn.Module,
    images: torch.Tensor,
    masks: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module | None = None,
) -> float:
    """Run a single optimisation step and return the loss before the update.

    Args:
        model: the segmentation network.
        images: input batch, (batch, channels, h, w).
        masks: integer target masks, (batch, h, w).
        optimizer: a configured optimiser holding the model parameters.
        criterion: loss function, defaults to cross entropy over classes.

    Returns:
        The scalar loss value computed on this batch before the parameters move.
    """
    if criterion is None:
        criterion = nn.CrossEntropyLoss()

    model.train()
    optimizer.zero_grad()

    logits = model(images)
    loss = criterion(logits, masks)
    loss.backward()
    optimizer.step()

    return float(loss.detach().item())
