from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Iterable, Literal, Sequence

from textual.app import ComposeResult
from textual.containers import Vertical
from textual.widgets import Static
from textual_plotext import PlotextPlot


MetricPoint = tuple[float, float]
MetricGoal = Literal["min", "max"]


@dataclass(frozen=True)
class FineTuneMetricSnapshot:
    """Display-ready fine-tune status and metric series."""

    job_id: str = ""
    status: str = "unknown"
    n_events: int = 0
    latest_step: float | None = None
    latest_loss: float | None = None
    latest_validation_loss: float | None = None
    latest_accuracy: float | None = None
    tuned_model: str | None = None
    loss_points: tuple[MetricPoint, ...] = ()
    validation_loss_points: tuple[MetricPoint, ...] = ()
    accuracy_points: tuple[MetricPoint, ...] = ()

    @classmethod
    def from_job_status(
        cls,
        job_status: object,
        *,
        loss_points: Iterable[MetricPoint] = (),
        validation_loss_points: Iterable[MetricPoint] = (),
        accuracy_points: Iterable[MetricPoint] = (),
    ) -> FineTuneMetricSnapshot:
        """Build a snapshot from sf_aug_harness.engine.monitor.JobStatus-like data."""

        return cls(
            job_id=str(getattr(job_status, "job_id", "")),
            status=str(getattr(job_status, "status", "unknown")),
            n_events=int(getattr(job_status, "n_events", 0) or 0),
            latest_step=_optional_float(getattr(job_status, "latest_step", None)),
            latest_loss=_optional_float(getattr(job_status, "latest_loss", None)),
            latest_validation_loss=_optional_float(getattr(job_status, "latest_validation_loss", None)),
            latest_accuracy=_optional_float(getattr(job_status, "latest_accuracy", None)),
            tuned_model=getattr(job_status, "tuned_model", None),
            loss_points=_normalize_points(loss_points),
            validation_loss_points=_normalize_points(validation_loss_points),
            accuracy_points=_normalize_points(accuracy_points),
        )


@dataclass(frozen=True)
class MetricSeries:
    label: str
    points: tuple[MetricPoint, ...]
    goal: MetricGoal

    @property
    def latest(self) -> MetricPoint:
        return self.points[-1]

    @property
    def best(self) -> MetricPoint:
        key = min if self.goal == "min" else max
        return key(self.points, key=lambda point: point[1])


class FineTuneMetricsView(Vertical):
    """Status and plotext charts for fine-tune monitoring."""

    DEFAULT_CSS = """
    FineTuneMetricsView {
        height: 36;
        padding: 1 2;
        border: round $accent;
        background: $panel;
    }
    FineTuneMetricsView Static {
        height: auto;
        margin-bottom: 1;
    }
    FineTuneMetricsView PlotextPlot {
        height: 1fr;
        min-height: 10;
        margin-bottom: 1;
    }
    """

    def __init__(self, snapshot: FineTuneMetricSnapshot | None = None, *, id: str | None = None) -> None:
        self.snapshot = snapshot or FineTuneMetricSnapshot()
        super().__init__(id=id)

    def compose(self) -> ComposeResult:
        yield Static(render_metrics_text(self.snapshot), id="ft-metrics-summary")
        yield PlotextPlot(id="ft-loss-plot")
        yield PlotextPlot(id="ft-accuracy-plot")

    def on_mount(self) -> None:
        self.refresh_metrics()

    def update_snapshot(self, snapshot: FineTuneMetricSnapshot) -> None:
        self.snapshot = snapshot
        if self.is_mounted:
            self.refresh_metrics()

    def refresh_metrics(self) -> None:
        self.query_one("#ft-metrics-summary", Static).update(render_metrics_text(self.snapshot))
        self.configure_loss_plot(self.query_one("#ft-loss-plot", PlotextPlot))
        self.configure_accuracy_plot(self.query_one("#ft-accuracy-plot", PlotextPlot))

    def update_from_job_status(
        self,
        job_status: object,
        *,
        loss_points: Iterable[MetricPoint] = (),
        validation_loss_points: Iterable[MetricPoint] = (),
        accuracy_points: Iterable[MetricPoint] = (),
    ) -> None:
        self.update_snapshot(
            FineTuneMetricSnapshot.from_job_status(
                job_status,
                loss_points=loss_points,
                validation_loss_points=validation_loss_points,
                accuracy_points=accuracy_points,
            )
        )

    def configure_loss_plot(self, plot: PlotextPlot) -> None:
        plot.plt.clear_figure()
        plot.plt.title("Loss")
        plot.plt.xlabel("Training step")
        plot.plt.ylabel("Loss")
        if self.snapshot.loss_points:
            _plot_series(plot, self.snapshot.loss_points, label="Training Loss")
        if self.snapshot.validation_loss_points:
            _plot_series(plot, self.snapshot.validation_loss_points, label="Validation Loss")
        plot.refresh()

    def configure_accuracy_plot(self, plot: PlotextPlot) -> None:
        plot.plt.clear_figure()
        plot.plt.title("Accuracy")
        plot.plt.xlabel("Training step")
        plot.plt.ylabel("Accuracy")
        if self.snapshot.accuracy_points:
            _plot_series(plot, self.snapshot.accuracy_points, label="Accuracy")
        plot.refresh()


def visible_metric_series(snapshot: FineTuneMetricSnapshot) -> tuple[MetricSeries, ...]:
    """Return only metric series that have real points to render."""

    series: list[MetricSeries] = []
    if snapshot.loss_points:
        series.append(MetricSeries("Training Loss", snapshot.loss_points, "min"))
    if snapshot.validation_loss_points:
        series.append(MetricSeries("Validation Loss", snapshot.validation_loss_points, "min"))
    if snapshot.accuracy_points:
        series.append(MetricSeries("Accuracy", snapshot.accuracy_points, "max"))
    return tuple(series)


def render_metrics_text(snapshot: FineTuneMetricSnapshot) -> str:
    lines = [
        _header_line(snapshot),
        _summary_line(snapshot),
    ]
    if snapshot.tuned_model:
        lines.append(f"Model: {snapshot.tuned_model}")

    series = visible_metric_series(snapshot)
    if not series:
        lines.append("No fine-tune metrics available yet.")
        return "\n".join(lines)

    for item in series:
        latest_step, latest_value = item.latest
        best_step, best_value = item.best
        best_label = "min" if item.goal == "min" else "max"
        lines.append(
            f"{item.label:<15} "
            f"last {_format_value(latest_value)} @ step {_format_step(latest_step)}  "
            f"{best_label} {_format_value(best_value)} @ step {_format_step(best_step)}"
        )
    return "\n".join(lines)


def _header_line(snapshot: FineTuneMetricSnapshot) -> str:
    job = snapshot.job_id or "unassigned"
    return f"Fine-tune metrics: {job} [{snapshot.status or 'unknown'}]"


def _summary_line(snapshot: FineTuneMetricSnapshot) -> str:
    parts = [
        f"Events: {snapshot.n_events}",
        f"Step: {_format_optional_step(snapshot.latest_step)}",
        f"Training loss: {_format_optional_value(snapshot.latest_loss)}",
    ]
    if snapshot.validation_loss_points:
        parts.append(f"Validation loss: {_format_optional_value(snapshot.latest_validation_loss)}")
    parts.append(f"Accuracy: {_format_optional_value(snapshot.latest_accuracy)}")
    return "   ".join(parts)


def _normalize_points(points: Iterable[MetricPoint]) -> tuple[MetricPoint, ...]:
    normalized: list[MetricPoint] = []
    for step, value in points:
        step_float = _optional_float(step)
        value_float = _optional_float(value)
        if step_float is None or value_float is None:
            continue
        normalized.append((step_float, value_float))
    return tuple(sorted(normalized, key=lambda point: point[0]))


def _optional_float(value: object) -> float | None:
    if value is None:
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    if not isfinite(result):
        return None
    return result


def _format_optional_value(value: float | None) -> str:
    if value is None:
        return "-"
    return _format_value(value)


def _format_value(value: float) -> str:
    return f"{value:.4f}"


def _format_optional_step(value: float | None) -> str:
    if value is None:
        return "-"
    return _format_step(value)


def _format_step(value: float) -> str:
    if value.is_integer():
        return str(int(value))
    return f"{value:.2f}"


def _plot_series(plot: PlotextPlot, points: Sequence[MetricPoint], *, label: str) -> None:
    sampled = _sample_points(points, width=300)
    steps = [step for step, _value in sampled]
    values = [value for _step, value in sampled]
    plot.plt.plot(steps, values, label=label)


def _sample_points(points: Sequence[MetricPoint], *, width: int) -> list[MetricPoint]:
    if len(points) <= width:
        return list(points)
    last_index = len(points) - 1
    return [points[round(index * last_index / (width - 1))] for index in range(width)]
