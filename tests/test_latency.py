import pytest

from src.model import FastSegNet
from src.latency import measure_latency, LatencyReport


def test_latency_returns_positive_measurement():
    model = FastSegNet(num_classes=2, base_channels=8)
    report = measure_latency(model, input_shape=(1, 3, 64, 64), runs=5, warmup=1)
    assert isinstance(report, LatencyReport)
    assert report.mean_ms > 0.0
    assert report.fps > 0.0


def test_latency_fps_consistent_with_mean_time():
    model = FastSegNet(num_classes=2, base_channels=8)
    report = measure_latency(model, input_shape=(2, 3, 48, 48), runs=4, warmup=1)
    # fps should equal images per second derived from the per pass time.
    expected_fps = report.batch_size / (report.mean_ms / 1000.0)
    assert report.fps == pytest.approx(expected_fps, rel=1e-6)
    assert report.runs == 4
    assert report.batch_size == 2


def test_latency_rejects_bad_arguments():
    model = FastSegNet(base_channels=8)
    with pytest.raises(ValueError):
        measure_latency(model, runs=0)
    with pytest.raises(ValueError):
        measure_latency(model, input_shape=(1, 3, 64))
