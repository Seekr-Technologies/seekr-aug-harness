from __future__ import annotations

from types import SimpleNamespace

from sf_aug_harness.tui.widgets.ft_metrics import (
    FineTuneMetricSnapshot,
    FineTuneMetricsView,
    render_metrics_text,
    visible_metric_series,
)


def test_validation_loss_series_is_omitted_without_points() -> None:
    snapshot = FineTuneMetricSnapshot(
        job_id="ft-123",
        status="running",
        n_events=3,
        latest_step=2,
        latest_loss=0.72,
        latest_validation_loss=None,
        latest_accuracy=0.61,
        loss_points=((0, 1.2), (1, 0.92), (2, 0.72)),
        validation_loss_points=(),
        accuracy_points=((1, 0.5), (2, 0.61)),
    )

    labels = [series.label for series in visible_metric_series(snapshot)]
    rendered = render_metrics_text(snapshot)

    assert labels == ["Training Loss", "Accuracy"]
    assert "Validation Loss" not in rendered
    assert "Validation loss" not in rendered


def test_validation_loss_series_is_rendered_when_points_exist() -> None:
    snapshot = FineTuneMetricSnapshot(
        job_id="ft-123",
        status="running",
        n_events=4,
        latest_step=3,
        latest_loss=0.63,
        latest_validation_loss=0.69,
        latest_accuracy=0.66,
        loss_points=((0, 1.2), (1, 0.9), (3, 0.63)),
        validation_loss_points=((1, 0.8), (3, 0.69)),
        accuracy_points=((1, 0.5), (3, 0.66)),
    )

    labels = [series.label for series in visible_metric_series(snapshot)]
    rendered = render_metrics_text(snapshot)

    assert labels == ["Training Loss", "Validation Loss", "Accuracy"]
    assert "Validation Loss" in rendered
    assert "Validation loss: 0.6900" in rendered


def test_widget_updates_from_monitor_job_status_shape() -> None:
    widget = FineTuneMetricsView(id="ft-metrics")
    job_status = SimpleNamespace(
        job_id="ft-abc",
        status="completed",
        n_events=5,
        latest_step=4,
        latest_loss=0.41,
        latest_validation_loss=0.45,
        latest_accuracy=0.77,
        tuned_model="model-1",
    )

    widget.update_from_job_status(
        job_status,
        loss_points=[(2, 0.7), (4, 0.41)],
        validation_loss_points=[(4, 0.45)],
        accuracy_points=[(2, 0.65), (4, 0.77)],
    )

    assert widget.snapshot.job_id == "ft-abc"
    assert widget.snapshot.status == "completed"
    rendered = render_metrics_text(widget.snapshot)
    assert "model-1" in rendered
    assert "Validation Loss" in rendered


def test_widget_does_not_synthesize_validation_loss_from_status_only() -> None:
    widget = FineTuneMetricsView(id="ft-metrics")
    job_status = SimpleNamespace(
        job_id="ft-no-val",
        status="running",
        n_events=2,
        latest_step=2,
        latest_loss=0.5,
        latest_validation_loss=0.49,
        latest_accuracy=None,
        tuned_model=None,
    )

    widget.update_from_job_status(job_status, loss_points=[(1, 0.8), (2, 0.5)])

    rendered = render_metrics_text(widget.snapshot)
    assert "Training Loss" in rendered
    assert "Validation Loss" not in rendered
    assert "Validation loss" not in rendered
