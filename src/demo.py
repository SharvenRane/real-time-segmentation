"""A small end to end demo.

Running this file builds the network, prints a latency report, then runs a
handful of training steps on synthetic masks so you can watch the loss fall.
"""

from __future__ import annotations

import torch

from .model import FastSegNet
from .latency import measure_latency
from .train import train_step, make_synthetic_batch


def main() -> None:
    num_classes = 3
    model = FastSegNet(in_channels=3, num_classes=num_classes, base_channels=16)

    report = measure_latency(model, input_shape=(1, 3, 128, 128), runs=20, warmup=3)
    print(
        f"latency: {report.mean_ms:.2f} ms per pass, "
        f"{report.fps:.1f} fps over {report.runs} runs"
    )

    images, masks = make_synthetic_batch(
        batch_size=4, in_channels=3, num_classes=num_classes, size=64, seed=0
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)

    for step in range(10):
        loss = train_step(model, images, masks, optimizer)
        print(f"step {step:02d}  loss {loss:.4f}")


if __name__ == "__main__":
    main()
