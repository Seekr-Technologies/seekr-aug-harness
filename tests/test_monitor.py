from __future__ import annotations

from types import SimpleNamespace

from sf_aug_harness.engine.monitor import extract_metric_points


def test_extract_metric_points_does_not_synthesize_validation_loss() -> None:
    events = [
        SimpleNamespace(epoch=0.1, loss=3.3154, accuracy=0.4628, validation_loss=None),
        SimpleNamespace(epoch=0.2, loss=2.1000, accuracy=0.7000, validation_loss=None),
    ]

    loss_points, val_loss_points, accuracy_points = extract_metric_points(events)

    assert loss_points
    assert accuracy_points
    assert val_loss_points == []


def test_extract_metric_points_keeps_real_validation_loss() -> None:
    events = [
        SimpleNamespace(epoch=0.1, loss=3.0, accuracy=0.5, validation_loss=None),
        SimpleNamespace(epoch=0.2, loss=2.0, accuracy=0.7, validation_loss=2.5),
    ]

    _loss_points, val_loss_points, _accuracy_points = extract_metric_points(events)

    assert val_loss_points == [(2.0, 2.5)]
