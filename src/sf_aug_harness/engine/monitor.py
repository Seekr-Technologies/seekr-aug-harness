import argparse
import asyncio
import json
import os
from collections.abc import AsyncIterator, Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from seekrai import SeekrFlow

from sf_aug_harness.engine.runtime_paths import jobs_dir


@dataclass
class JobStatus:
    job_id: str
    status: str
    n_events: int
    latest_step: float | None = None
    latest_loss: float | None = None
    latest_validation_loss: float | None = None
    latest_accuracy: float | None = None
    tuned_model: str | None = None


@dataclass
class JobMetrics:
    job_status: JobStatus
    loss_points: list[tuple[float, float]]
    validation_loss_points: list[tuple[float, float]]
    accuracy_points: list[tuple[float, float]]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render fine-tuning loss and accuracy curves.")
    parser.add_argument(
        "--ft-id",
        dest="ft_ids",
        nargs="*",
        help=(
            "One or more fine-tune job identifiers. If omitted, reads from "
            ".sf-aug-harness/jobs/ft_job_ids.json or SEEKR_FINE_TUNE_ID env var."
        ),
    )
    parser.add_argument(
        "--sidecar-dir",
        type=Path,
        help=(
            "Directory containing ft_job_ids.json. Defaults to "
            ".sf-aug-harness/jobs in the current working directory."
        ),
    )
    return parser.parse_args()


def job_ids_path(sidecar_dir: Path | None = None) -> Path:
    return (sidecar_dir or jobs_dir()) / "ft_job_ids.json"


def resolve_ft_ids(args: argparse.Namespace) -> list[str]:
    """Resolve fine-tune IDs from args, ft_job_ids.json, or env var."""
    if args.ft_ids:
        return args.ft_ids

    path = job_ids_path(args.sidecar_dir)
    if path.exists():
        data = json.loads(path.read_text())
        ids = [job["ft_id"] for job in data]
        print(f"Loaded {len(ids)} job ID(s) from {path}")
        return ids

    env_id = os.getenv("SEEKR_FINE_TUNE_ID")
    if env_id:
        return [env_id]

    raise RuntimeError(
        "No fine-tune IDs provided. Pass --ft-id, set SEEKR_FINE_TUNE_ID, "
        f"or create {path} by running `sf-aug-harness finetune` first."
    )


def build_output_path(ft_id: str) -> Path:
    """Return a descriptive output filepath for plots."""
    safe_id = "".join(char if char.isalnum() or char in {"-", "_"} else "_" for char in ft_id)
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return Path("plots") / f"{safe_id}_loss_accuracy_{timestamp}.png"


def _status_value(value) -> str:
    if value is None:
        return "unknown"
    return getattr(value, "value", str(value))


def _latest(points: list[tuple[float, float]]) -> tuple[float | None, float | None]:
    if not points:
        return None, None
    return points[-1]


def get_job_summary(job_id: str, client: SeekrFlow | None = None) -> JobStatus:
    """Fetch one fine-tuning job and return a compact status summary."""
    return get_job_metrics(job_id, client).job_status


def get_job_metrics(job_id: str, client: SeekrFlow | None = None) -> JobMetrics:
    """Fetch one fine-tuning job and return status plus metric series."""
    if client is None:
        api_key = os.getenv("SEEKR_API_KEY")
        if not api_key:
            raise RuntimeError("SEEKR_API_KEY environment variable is required.")
        client = SeekrFlow(api_key=api_key)

    fine_tuning_run = client.fine_tuning.retrieve(job_id)
    events = list(getattr(fine_tuning_run, "events", []) or [])
    loss_points, val_loss_points, accuracy_points = extract_metric_points(events)
    latest_step, latest_loss = _latest(loss_points)
    _, latest_val_loss = _latest(val_loss_points)
    _, latest_accuracy = _latest(accuracy_points)
    tuned_model = (
        getattr(fine_tuning_run, "fine_tuned_model", None)
        or getattr(fine_tuning_run, "tuned_model", None)
        or getattr(fine_tuning_run, "model_id", None)
    )
    job_status = JobStatus(
        job_id=job_id,
        status=_status_value(getattr(fine_tuning_run, "status", None)),
        n_events=len(events),
        latest_step=latest_step,
        latest_loss=latest_loss,
        latest_validation_loss=latest_val_loss,
        latest_accuracy=latest_accuracy,
        tuned_model=tuned_model,
    )
    return JobMetrics(
        job_status=job_status,
        loss_points=loss_points,
        validation_loss_points=val_loss_points,
        accuracy_points=accuracy_points,
    )


async def poll_job(
    job_id: str,
    *,
    interval_sec: float = 30.0,
    client: SeekrFlow | None = None,
) -> AsyncIterator[JobStatus]:
    """Yield fine-tuning job summaries until the job reaches a terminal status."""
    terminal = {"completed", "failed", "cancelled", "canceled"}
    while True:
        summary = await asyncio.to_thread(get_job_summary, job_id, client)
        yield summary
        if summary.status.lower() in terminal:
            return
        await asyncio.sleep(interval_sec)


def _as_float(value) -> float | None:
    """Convert API metric values to float when possible."""
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def extract_metric_points(
    events: Sequence,
) -> tuple[list[tuple[float, float]], list[tuple[float, float]], list[tuple[float, float]]]:
    """Return (loss_points, validation_loss_points, accuracy_points) sorted by step."""
    loss_points: list[tuple[float, float]] = []
    val_loss_points: list[tuple[float, float]] = []
    accuracy_points: list[tuple[float, float]] = []
    epoch_last_step: dict[float, float] = {}
    step_counter = 0.0

    def epoch_key(value: float | None) -> float | None:
        if value is None:
            return None
        return round(value, 6)

    for idx, event in enumerate(events):
        epoch_value = _as_float(getattr(event, "epoch", None))
        step_value = _as_float(getattr(event, "step", None))
        epoch_idx = epoch_key(epoch_value)

        loss_value = _as_float(getattr(event, "loss", None))
        if loss_value is not None:
            if step_value is not None:
                step_counter = max(step_counter, step_value)
                x_value = step_counter
            else:
                step_counter += 1.0
                x_value = step_counter
            loss_points.append((x_value, loss_value))
            if epoch_idx is not None:
                prev = epoch_last_step.get(epoch_idx, x_value)
                epoch_last_step[epoch_idx] = max(prev, x_value)

        val_loss_value = _as_float(
            getattr(event, "validation_loss", None)
            or getattr(event, "val_loss", None)
            or getattr(event, "eval_loss", None)
        )
        if val_loss_value is not None:
            if step_value is not None:
                step_counter = max(step_counter, step_value)
                val_x = step_counter
            else:
                val_x = epoch_last_step.get(epoch_idx)
                if val_x is None and epoch_value is not None:
                    val_x = epoch_value
                if val_x is None:
                    val_x = step_counter
                if val_x < step_counter:
                    val_x = step_counter
            val_loss_points.append((val_x, val_loss_value))

        accuracy_value = _as_float(getattr(event, "accuracy", None))
        if accuracy_value is not None:
            if step_value is not None:
                step_counter = max(step_counter, step_value)
                acc_x = step_counter
            elif epoch_idx is not None and epoch_idx in epoch_last_step:
                acc_x = epoch_last_step[epoch_idx]
            elif step_counter >= 0:
                acc_x = step_counter
            else:
                acc_x = float(idx)
            accuracy_points.append((acc_x, accuracy_value))

    loss_points.sort(key=lambda item: item[0])
    val_loss_points.sort(key=lambda item: item[0])
    accuracy_points.sort(key=lambda item: item[0])

    if loss_points:
        first_step, first_loss = loss_points[0]
        if first_step != 0.0:
            loss_points.insert(0, (0.0, first_loss))

    return loss_points, val_loss_points, accuracy_points


def smooth_series(
    data: Sequence[tuple[float, float]],
    kernel_size: int = 13,
    sigma: float = 3.5,
) -> list[tuple[float, float]]:
    """Apply a Gaussian-weighted moving average for smooth curves."""
    if len(data) < 3 or kernel_size <= 1:
        return list(data)

    steps, values = zip(*data, strict=True)
    values_array = np.asarray(values, dtype=float)

    kernel_size = min(
        kernel_size, len(values_array) if len(values_array) % 2 else len(values_array) - 1
    )
    if kernel_size < 3:
        return list(data)

    if kernel_size % 2 == 0:
        kernel_size += 1

    offsets = np.arange(kernel_size) - kernel_size // 2
    kernel = np.exp(-0.5 * (offsets / sigma) ** 2)
    kernel /= kernel.sum()

    pad_width = kernel_size // 2
    padded = np.pad(values_array, pad_width, mode="edge")
    smoothed_values = np.convolve(padded, kernel, mode="valid")

    smoothed_list = list(zip(steps, smoothed_values.tolist(), strict=True))
    if smoothed_list:
        smoothed_list[0] = (steps[0], values[0])
        if len(smoothed_list) > 1:
            smoothed_list[-1] = (steps[-1], values[-1])
    return smoothed_list


def _setup_axis(ax, title: str) -> None:
    ax.set_title(title, fontsize=16, fontweight="bold", pad=12)
    ax.set_facecolor("#f7f7f7")
    ax.grid(color="#d9d9d9", linestyle="-", linewidth=0.8, alpha=0.7)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))


def _plot_series(
    ax,
    data: list[tuple[float, float]],
    color: str,
    series_name: str,
    annotate: str,
    axis_label: str | None = None,
    fill: bool = True,
) -> Line2D | None:
    if not data:
        ax.text(
            0.5,
            0.5,
            f"No {series_name.lower()} data available yet",
            fontsize=13,
            color="#666666",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
        if axis_label:
            ax.set_ylabel(axis_label, fontsize=14)
        return None

    # Smooth the progression for a polished curve.
    smoothed = smooth_series(data, kernel_size=13, sigma=3.5)
    smoothed_steps, smoothed_values = zip(*smoothed, strict=True)
    raw_steps, raw_values = zip(*data, strict=True)

    (line,) = ax.plot(
        smoothed_steps,
        smoothed_values,
        color=color,
        linewidth=3.0,
        label=series_name,
    )
    if fill:
        ax.fill_between(smoothed_steps, smoothed_values, color=color, alpha=0.18)
    if axis_label:
        ax.set_ylabel(axis_label, fontsize=14)

    highlight_idx = raw_values.index(min(raw_values) if annotate == "min" else max(raw_values))
    highlight_step = raw_steps[highlight_idx]
    highlight_value = raw_values[highlight_idx]

    ax.scatter(
        [highlight_step],
        [highlight_value],
        s=120,
        color="#ff9f1c",
        zorder=5,
        edgecolor="white",
        linewidth=1.5,
    )
    value_range = max(raw_values) - min(raw_values)
    if value_range == 0:
        value_range = max(abs(highlight_value), 1.0)
    offset = 0.03 * value_range
    y_offset = highlight_value + (offset if annotate == "max" else -offset)

    ax.annotate(
        f"{'Min' if annotate == 'min' else 'Max'} {series_name.lower()}: {highlight_value:.4f}",
        xy=(highlight_step, highlight_value),
        xytext=(highlight_step, y_offset),
        textcoords="data",
        fontsize=12,
        fontweight="medium",
        color="#333333",
        ha="center",
        arrowprops=dict(arrowstyle="->", color="#ff9f1c", linewidth=1.2),
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#ff9f1c", alpha=0.85),
    )
    return line


def plot_metrics(
    loss_points: Iterable[tuple[float, float]],
    val_loss_points: Iterable[tuple[float, float]],
    accuracy_points: Iterable[tuple[float, float]],
    output_path: Path,
) -> Path:
    plt.style.use("seaborn-v0_8-darkgrid")

    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True, constrained_layout=True)
    fig.patch.set_facecolor("#fbfbfb")
    fig.suptitle(
        "Fine-tuning Loss & Accuracy Over Training", fontsize=18, fontweight="bold", y=0.98
    )

    loss_points = list(loss_points)
    val_loss_points = list(val_loss_points)
    accuracy_points = list(accuracy_points)

    _setup_axis(axes[0], "Loss")
    legend_handles: list[Line2D] = []
    train_line = _plot_series(
        axes[0],
        loss_points,
        "#4c72b0",
        "Training Loss",
        annotate="min",
        axis_label="Loss",
        fill=True,
    )
    if train_line:
        legend_handles.append(train_line)

    val_axis_label = None if legend_handles else "Loss"
    val_line = _plot_series(
        axes[0],
        val_loss_points,
        "#c44e52",
        "Validation Loss",
        annotate="min",
        axis_label=val_axis_label,
        fill=False,
    )
    if val_line:
        legend_handles.append(val_line)

    if legend_handles:
        axes[0].legend(handles=legend_handles, loc="best")

    _setup_axis(axes[1], "Accuracy")
    if accuracy_points:
        min_acc = min(value for _, value in accuracy_points)
        max_acc = max(value for _, value in accuracy_points)
        if 0.0 <= min_acc <= 1.0 and 0.0 <= max_acc <= 1.05:
            axes[1].set_ylim(0, 1)
    _plot_series(
        axes[1],
        accuracy_points,
        "#55a868",
        "Accuracy",
        annotate="max",
        axis_label="Accuracy",
        fill=True,
    )
    axes[1].set_xlabel("Training Steps", fontsize=14)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, facecolor=fig.get_facecolor())
    plt.close(fig)
    return output_path


def main() -> None:
    args = parse_args()
    api_key = os.getenv("SEEKR_API_KEY")
    if not api_key:
        raise RuntimeError(
            "SEEKR_API_KEY environment variable is required to fetch fine-tuning events."
        )

    ft_ids = resolve_ft_ids(args)
    client = SeekrFlow(api_key=api_key)

    for ft_id in ft_ids:
        print(f"\n--- {ft_id} ---")
        fine_tuning_run = client.fine_tuning.retrieve(ft_id)
        status = fine_tuning_run.status.value
        print(f"  Status: {status}")

        events = getattr(fine_tuning_run, "events", [])
        if not events:
            print("  No events yet, skipping plot.")
            continue

        loss_points, val_loss_points, accuracy_points = extract_metric_points(events)
        output_path = build_output_path(ft_id)
        saved_path = plot_metrics(loss_points, val_loss_points, accuracy_points, output_path)
        print(f"  Saved plot: {saved_path}")


if __name__ == "__main__":
    main()
