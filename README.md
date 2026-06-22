# real-time-segmentation

A lightweight semantic segmentation model with a timing harness that reports
frames per second. The goal is a network small enough to run quickly on a CPU
while still producing a full resolution class map for every pixel.

## What is inside

The model, `FastSegNet`, follows the encoder, bottleneck, decoder shape that
shows up across many fast segmentation networks. Most of its convolutions are
depthwise separable, which factorises a normal convolution into a cheap
per channel step and a pointwise mixing step. That factorisation is the main
reason a forward pass stays inexpensive. The encoder downsamples twice, the
bottleneck works on the coarse feature map, and the decoder upsamples back to
the original resolution so the output has shape
`(batch, num_classes, height, width)`.

The timing harness, `measure_latency`, runs a few warm up passes so that lazy
allocation does not skew the reading, times a set of real forward passes, then
converts the result into a per pass time in milliseconds and a frames per
second figure.

The training helpers build synthetic images together with masks whose class at
each pixel is decided by the local image intensity. Because that relationship
is deterministic, a working training step has a genuine signal to fit and the
loss comes down when you overfit a single batch.

## Layout

```
src/
  model.py      FastSegNet and the depthwise separable block
  latency.py    measure_latency and the LatencyReport dataclass
  train.py      synthetic data and a single training step
  demo.py       end to end script: latency print then a short training run
tests/
  test_model.py     output shape, finiteness, input validation
  test_latency.py   positive measurement, fps and mean time agreement
  test_train.py     synthetic labels in range, loss decreases over steps
```

## Install

```
pip install -r requirements.txt
```

## Run the tests

```
python -m pytest tests/ -q
```

All twelve tests pass on CPU. They use tiny tensors and synthetic data, so
nothing is downloaded.

## Try the demo

```
python -m src.demo
```

On a local CPU run this printed a latency report and then ten training steps
whose loss fell from about 1.15 to about 1.04 on a fixed synthetic batch. The
exact latency number depends on your machine, so treat the printed frames per
second as a reading for your own hardware rather than a fixed claim.

## Using the pieces directly

```python
import torch
from src.model import FastSegNet
from src.latency import measure_latency
from src.train import make_synthetic_batch, train_step

model = FastSegNet(in_channels=3, num_classes=4, base_channels=16)

# Forward pass: logits at the input resolution.
logits = model(torch.randn(1, 3, 128, 128))

# Throughput on your machine.
report = measure_latency(model, input_shape=(1, 3, 128, 128))
print(report.fps, "fps")

# One optimisation step on synthetic masks.
images, masks = make_synthetic_batch(num_classes=4, size=64)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
loss = train_step(model, images, masks, optimizer)
```
