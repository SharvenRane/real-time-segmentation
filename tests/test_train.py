import torch

from src.model import FastSegNet
from src.train import train_step, make_synthetic_batch


def test_synthetic_batch_shapes_and_labels():
    images, masks = make_synthetic_batch(
        batch_size=3, in_channels=3, num_classes=4, size=32, seed=0
    )
    assert images.shape == (3, 3, 32, 32)
    assert masks.shape == (3, 32, 32)
    assert masks.dtype == torch.long
    assert masks.min() >= 0
    assert masks.max() < 4


def test_training_step_reduces_loss():
    torch.manual_seed(0)
    num_classes = 3
    model = FastSegNet(in_channels=3, num_classes=num_classes, base_channels=8)
    images, masks = make_synthetic_batch(
        batch_size=4, in_channels=3, num_classes=num_classes, size=32, seed=1
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)

    first_loss = train_step(model, images, masks, optimizer)
    last_loss = first_loss
    for _ in range(15):
        last_loss = train_step(model, images, masks, optimizer)

    # Overfitting one fixed batch should pull the loss meaningfully down.
    assert last_loss < first_loss


def test_single_train_step_returns_float():
    model = FastSegNet(num_classes=2, base_channels=8)
    images, masks = make_synthetic_batch(
        batch_size=2, in_channels=3, num_classes=2, size=32, seed=2
    )
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    loss = train_step(model, images, masks, optimizer)
    assert isinstance(loss, float)
    assert loss > 0.0
