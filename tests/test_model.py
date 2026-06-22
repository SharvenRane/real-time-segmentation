import pytest
import torch

from src.model import FastSegNet


def test_forward_output_shape_matches_input_resolution():
    model = FastSegNet(in_channels=3, num_classes=5, base_channels=8)
    x = torch.randn(2, 3, 96, 96)
    out = model(x)
    # One score map per class, at the input resolution, for every item.
    assert out.shape == (2, 5, 96, 96)


def test_forward_handles_non_square_input():
    model = FastSegNet(in_channels=1, num_classes=3, base_channels=8)
    x = torch.randn(1, 1, 64, 80)
    out = model(x)
    assert out.shape == (1, 3, 64, 80)


def test_output_is_finite():
    model = FastSegNet(num_classes=4, base_channels=8)
    out = model(torch.randn(1, 3, 64, 64))
    assert torch.isfinite(out).all()


def test_rejects_wrong_channel_count():
    model = FastSegNet(in_channels=3, num_classes=2, base_channels=8)
    with pytest.raises(ValueError):
        model(torch.randn(1, 1, 64, 64))


def test_rejects_non_4d_input():
    model = FastSegNet(base_channels=8)
    with pytest.raises(ValueError):
        model(torch.randn(3, 64, 64))


def test_invalid_construction_raises():
    with pytest.raises(ValueError):
        FastSegNet(num_classes=0)
    with pytest.raises(ValueError):
        FastSegNet(in_channels=0)
