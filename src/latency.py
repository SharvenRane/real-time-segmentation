"""A timing harness that reports throughput for a segmentation model.

The utility runs a few warm up iterations so that lazy allocations and any
just in time setup do not pollute the measurement, then times a set of real
forward passes and converts the result into frames per second.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Sequence

import torch
import torch.nn as nn


@dataclass
class LatencyReport:
    """The outcome of a latency measurement.

    Attributes:
        mean_ms: average wall clock time for one forward pass in milliseconds.
        fps: frames per second, derived from the per image time.
        runs: number of timed iterations.
        batch_size: batch size used during timing.
    """

    mean_ms: float
    fps: float
    runs: int
    batch_size: int


def measure_latency(
    model: nn.Module,
    input_shape: Sequence[int] = (1, 3, 128, 128),
    runs: int = 20,
    warmup: int = 3,
    device: str = "cpu",
) -> LatencyReport:
    """Time a model and return throughput figures.

    Args:
        model: the network to benchmark.
        input_shape: shape of the synthetic input, (batch, channels, h, w).
        runs: number of timed forward passes.
        warmup: number of untimed forward passes before timing starts.
        device: torch device string.

    Returns:
        A LatencyReport with the mean per pass time and frames per second.
    """
    if runs < 1:
        raise ValueError("runs must be at least 1")
    if warmup < 0:
        raise ValueError("warmup cannot be negative")
    if len(input_shape) != 4:
        raise ValueError("input_shape must have four entries")

    batch_size = int(input_shape[0])
    if batch_size < 1:
        raise ValueError("batch size must be at least 1")

    torch_device = torch.device(device)
    model = model.to(torch_device)
    model.eval()

    sample = torch.randn(*input_shape, device=torch_device)

    with torch.no_grad():
        for _ in range(warmup):
            model(sample)

        start = time.perf_counter()
        for _ in range(runs):
            model(sample)
        elapsed = time.perf_counter() - start

    # Guard against a zero reading from a very fast model on a coarse clock.
    elapsed = max(elapsed, 1e-9)

    total_images = runs * batch_size
    mean_ms = (elapsed / runs) * 1000.0
    fps = total_images / elapsed

    return LatencyReport(
        mean_ms=mean_ms,
        fps=fps,
        runs=runs,
        batch_size=batch_size,
    )
