"""Real time semantic segmentation package."""

from .model import FastSegNet
from .latency import measure_latency, LatencyReport
from .train import train_step, make_synthetic_batch

__all__ = [
    "FastSegNet",
    "measure_latency",
    "LatencyReport",
    "train_step",
    "make_synthetic_batch",
]
