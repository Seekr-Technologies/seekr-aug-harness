import argparse
import json
import os
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import List, Optional, Tuple

from seekrai import SeekrFlow
from seekrai.types import FilePurpose, InfrastructureConfig, LoRAConfig, TrainingConfig

from sf_aug_harness.engine.runtime_paths import jobs_dir


TRAINING_DEFAULTS = {
    "n_epochs": 5,
    "n_checkpoints": 1,
    "batch_size": 1,
    "learning_rate": 2e-5,
    "max_length": 128000,
    "gradient_checkpointing": True,
}

LORA_DEFAULTS = {
    "r": 128,
    "alpha": 128,
}

INFRA_DEFAULTS = {
    "n_accel": 1,
    "accel_type": "MI300X",
}

DEFAULT_TRAIN_RATIO = 0.9
DEFAULT_SPLIT_SEED = 13
SPLIT_OUTPUT_DIR = Path("datasets")


def format_learning_rate(value: float) -> str:
    formatted = f"{value:g}"
    return formatted.replace("e-0", "e-").replace("e+0", "e+")


def _slugify_component(value: str) -> str:
    sanitized = "".join(ch.lower() if ch.isalnum() else "-" for ch in value)
    sanitized = sanitized.strip("-")
    parts = [part for part in sanitized.split("-") if part]
    return "-".join(parts) if parts else "unnamed"


def derive_experiment_name(
    base_model: str,
    dataset_label: Optional[str],
    use_lora: bool,
    args: argparse.Namespace,
) -> str:
    suffix = _slugify_component(base_model.split("/")[-1])
    dataset_fragment = _slugify_component(dataset_label) if dataset_label else "dataset"
    mode = "lora" if use_lora else "full"
    lr_fragment = format_learning_rate(args.learning_rate)
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    components = [
        timestamp,
        dataset_fragment,
        suffix,
        mode,
        f"e{args.n_epochs}",
        f"bs{args.batch_size}",
        f"lr{lr_fragment}",
    ]
    components.append("gc" if args.gradient_checkpointing else "nogc")
    if args.n_checkpoints > 1:
        components.append(f"ckpt{args.n_checkpoints}")
    if use_lora:
        components.append(f"r{args.lora_r}-a{args.lora_alpha}")
    return "-".join(components)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Launch a LoRA fine-tuning job.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--dataset",
        nargs="+",
        help=(
            "One or more Seekr dataset identifiers or filenames. "
            "If a local path is provided, it will be uploaded. "
            "Each dataset launches a separate fine-tuning job."
        ),
    )
    parser.add_argument(
        "--training-file",
        action="append",
        dest="training_files",
        help=(
            "Local training dataset path or Seekr file id. May be passed "
            "multiple times. Client-facing alias for --dataset."
        ),
    )
    parser.add_argument(
        "--project",
        default="NIST ",
        help="Seekr project name that owns the dataset.",
    )
    parser.add_argument(
        "--project-id",
        help="Seekr project id. When provided, skips project-name lookup/creation.",
    )
    parser.add_argument(
        "--base-model",
        default="meta-llama/Llama-3.1-8B-Instruct",
        help="Base model to fine-tune.",
    )
    parser.add_argument(
        "--fine-tuning-mode",
        choices=("lora", "full"),
        default="lora",
        help="Set to 'full' to disable LoRA fine-tuning.",
    )
    parser.add_argument(
        "--n-accelerators",
        type=int,
        default=INFRA_DEFAULTS["n_accel"],
        help="Number of accelerators to request for the training job.",
    )
    parser.add_argument(
        "--accel-type",
        default=INFRA_DEFAULTS["accel_type"],
        help="Accelerator type to request for the training job.",
    )
    parser.add_argument(
        "--experiment-name",
        help="Optional experiment name to send to Seekr. Defaults to a generated name.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=TRAINING_DEFAULTS["batch_size"],
        help="Training batch size to use.",
    )
    parser.add_argument(
        "--n-epochs",
        type=int,
        default=TRAINING_DEFAULTS["n_epochs"],
        help="Number of training epochs.",
    )
    parser.add_argument(
        "--n-checkpoints",
        type=int,
        default=TRAINING_DEFAULTS["n_checkpoints"],
        help="Number of checkpoints to keep during training.",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=TRAINING_DEFAULTS["learning_rate"],
        help="Learning rate for training.",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=TRAINING_DEFAULTS["max_length"],
        help="Maximum sequence length for training examples.",
    )
    parser.add_argument(
        "--split-dataset",
        action="store_true",
        help="Split a local dataset into train and validation files before uploading.",
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=DEFAULT_TRAIN_RATIO,
        help="Portion of data allocated to the training split when splitting a dataset.",
    )
    parser.add_argument(
        "--split-seed",
        type=int,
        default=DEFAULT_SPLIT_SEED,
        help="Random seed used when shuffling examples prior to splitting.",
    )
    parser.add_argument(
        "--validation-dataset",
        help=(
            "Optional Seekr dataset identifier or filename for validation data. "
            "If provided, the dataset will be uploaded if it is a local file."
        ),
    )
    boolean_optional = getattr(argparse, "BooleanOptionalAction", None)
    if boolean_optional:
        parser.add_argument(
            "--gradient-checkpointing",
            action=boolean_optional,
            default=TRAINING_DEFAULTS["gradient_checkpointing"],
            help="Toggle gradient checkpointing.",
        )
    else:
        parser.add_argument(
            "--gradient-checkpointing",
            dest="gradient_checkpointing",
            action="store_true",
            help="Enable gradient checkpointing.",
        )
        parser.add_argument(
            "--no-gradient-checkpointing",
            dest="gradient_checkpointing",
            action="store_false",
            help="Disable gradient checkpointing.",
        )
        parser.set_defaults(gradient_checkpointing=TRAINING_DEFAULTS["gradient_checkpointing"])
    parser.add_argument(
        "--lora-r",
        type=int,
        default=LORA_DEFAULTS["r"],
        help="LoRA adapter rank (only applies when fine-tuning mode is 'lora').",
    )
    parser.add_argument(
        "--lora-alpha",
        type=int,
        default=LORA_DEFAULTS["alpha"],
        help="LoRA alpha scaling factor (only applies when fine-tuning mode is 'lora').",
    )
    parser.add_argument(
        "--wait",
        action="store_true",
        help="Wait for launched fine-tuning jobs to finish. By default, submit and return job IDs.",
    )
    parser.add_argument(
        "--sidecar-dir",
        type=Path,
        help=(
            "Directory for fine-tune job sidecars and ft_job_ids.json. "
            "Defaults to .sf-aug-harness/jobs in the current working directory."
        ),
    )
    return parser.parse_args()


def build_client() -> SeekrFlow:
    api_key = os.environ.get("SEEKR_API_KEY")
    if not api_key:
        raise RuntimeError("SEEKR_API_KEY environment variable must be set.")

    kwargs = {"api_key": api_key}
    base_url = os.environ.get("SEEKR_BASE_URL")
    if base_url:
        print(f"Using SEEKR_BASE_URL={base_url}")
        kwargs["base_url"] = base_url

    return SeekrFlow(**kwargs)


def find_obj_by_value(items, attr: str, value: str):
    for item in items:
        if getattr(item, attr, None) == value:
            return item
    return None


def read_jsonl(path: Path) -> List[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: Path, rows: List[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row))
            handle.write("\n")


def read_parquet_as_records(path: Path) -> List[dict]:
    import pyarrow.parquet as pq

    table = pq.read_table(str(path))
    col = table.column("messages")
    return [{"messages": col[i].as_py()} for i in range(table.num_rows)]


def write_parquet_from_records(path: Path, records: List[dict]) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    path.parent.mkdir(parents=True, exist_ok=True)
    messages = [r["messages"] for r in records]
    # Infer type from first record
    sample_type = pa.array([messages[0]]).type
    col = pa.array(messages, type=sample_type)
    table = pa.table({"messages": col})
    pq.write_table(table, str(path))


def split_local_dataset(
    source: Path,
    train_ratio: float,
    seed: int,
) -> Tuple[Path, Path]:
    is_parquet = source.suffix.lower() in (".parquet", ".pq")

    if is_parquet:
        records = read_parquet_as_records(source)
    else:
        records = read_jsonl(source)

    if not records:
        raise RuntimeError(f"No rows were found in '{source}'.")

    random.Random(seed).shuffle(records)
    split_index = max(1, min(len(records) - 1, int(len(records) * train_ratio)))
    train_records = records[:split_index]
    val_records = records[split_index:]

    base_name = source.stem
    suffix = source.suffix or ".jsonl"
    timestamp = int(time.time())
    train_path = SPLIT_OUTPUT_DIR / f"{base_name}_train_{timestamp}{suffix}"
    val_path = SPLIT_OUTPUT_DIR / f"{base_name}_val_{timestamp}{suffix}"

    if is_parquet:
        write_parquet_from_records(train_path, train_records)
        write_parquet_from_records(val_path, val_records)
    else:
        write_jsonl(train_path, train_records)
        write_jsonl(val_path, val_records)

    return train_path, val_path


def resolve_project(client: SeekrFlow, project_name: str):
    projects = client.projects.list().data
    project = find_obj_by_value(projects, "name", project_name)
    if project is None:
        print(f"Project '{project_name}' not found, creating it...")
        project = client.projects.create(
            name=project_name,
            description=f"Fine-tuning project: {project_name}",
        )
        print(f"Created project '{project_name}' (id={project.id})")
    return project


def resolve_project_from_args(client: SeekrFlow, args: argparse.Namespace):
    if args.project_id:
        return SimpleNamespace(id=args.project_id)
    return resolve_project(client, args.project)


def resolve_dataset(client: SeekrFlow, dataset: str):
    files_response = client.files.list()
    for file_obj in files_response.data:
        if file_obj.id == dataset or file_obj.filename == dataset:
            return file_obj

    expanded_path = os.path.abspath(os.path.expanduser(dataset))
    if os.path.isfile(expanded_path):
        print(f"Uploading local dataset '{expanded_path}'.")
        uploaded = client.files.upload(file=expanded_path, purpose=FilePurpose.FineTune)
        return uploaded

    raise RuntimeError(f"Unable to locate dataset with id/filename/path matching '{dataset}'.")


def job_ids_path(sidecar_dir: Path | None = None) -> Path:
    return (sidecar_dir or jobs_dir()) / "ft_job_ids.json"


def save_ft_ids(ft_ids: List[dict], sidecar_dir: Path | None = None) -> Path:
    path = job_ids_path(sidecar_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(ft_ids, indent=2), encoding="utf-8")
    print(f"Saved {len(ft_ids)} job ID(s) to {path}")
    return path


def datasets_from_args(args: argparse.Namespace) -> List[str]:
    datasets = list(args.dataset or [])
    datasets.extend(args.training_files or [])
    return datasets


def write_sidecar(
    job_id: str,
    command_str: str,
    args: argparse.Namespace,
    path: Path | None = None,
) -> Path:
    """Write a reproducibility sidecar for a launched fine-tuning job."""
    if path is not None:
        sidecar_path = path
    else:
        sidecar_dir = getattr(args, "sidecar_dir", None)
        sidecar_path = (sidecar_dir or jobs_dir()) / f"{job_id}.json"
    sidecar_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "job_id": job_id,
        "submitted_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "training_files": datasets_from_args(args),
        "project": getattr(args, "project", None),
        "project_id": getattr(args, "project_id", None),
        "base_model": args.base_model,
        "fine_tuning_mode": args.fine_tuning_mode,
        "hyperparameters": {
            "n_epochs": args.n_epochs,
            "n_checkpoints": args.n_checkpoints,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "max_length": args.max_length,
            "gradient_checkpointing": args.gradient_checkpointing,
            "lora_r": args.lora_r,
            "lora_alpha": args.lora_alpha,
        },
        "infrastructure": {
            "n_accelerators": args.n_accelerators,
            "accel_type": args.accel_type,
        },
        "command": command_str,
    }
    sidecar_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return sidecar_path


def wait_for_fine_tunes(client: SeekrFlow, ft_ids: List[str]) -> dict:
    """Poll all fine-tune jobs until they reach a terminal state."""
    pending = set(ft_ids)
    results = {}
    while pending:
        for ft_id in list(pending):
            fine_tune = client.fine_tuning.retrieve(ft_id)
            status = fine_tune.status.value
            print(f"  [{ft_id}] status: {status}")
            if status in ("failed", "completed"):
                results[ft_id] = status
                pending.discard(ft_id)
        if pending:
            print(f"  Waiting on {len(pending)} job(s)...")
            time.sleep(60)
    return results


def launch_job(
    client: SeekrFlow,
    project,
    args: argparse.Namespace,
    dataset_identifier: str,
) -> str:
    """Resolve a single dataset, build configs, and launch a fine-tune job. Returns the job ID."""
    use_lora = args.fine_tuning_mode == "lora"
    lora_config = None
    if use_lora:
        lora_config = LoRAConfig(r=args.lora_r, alpha=args.lora_alpha)

    train_file_id: Optional[str] = None
    val_file_id: Optional[str] = None
    dataset_label: Optional[str] = None

    if args.split_dataset:
        dataset_path = Path(os.path.abspath(os.path.expanduser(dataset_identifier)))
        if not dataset_path.is_file():
            raise RuntimeError(f"Dataset splitting requires a local file: {dataset_identifier}")
        train_path, val_path = split_local_dataset(dataset_path, args.train_ratio, args.split_seed)
        print(f"  Uploading training split: {train_path}")
        train_upload = client.files.upload(file=str(train_path), purpose=FilePurpose.FineTune)
        print(f"  Uploading validation split: {val_path}")
        val_upload = client.files.upload(file=str(val_path), purpose=FilePurpose.FineTune)
        train_file_id = train_upload.id
        val_file_id = val_upload.id
        dataset_label = dataset_path.name
    else:
        train_dataset = resolve_dataset(client, dataset_identifier)
        train_file_id = train_dataset.id
        dataset_label = getattr(train_dataset, "filename", None) or getattr(train_dataset, "id", None)

        if args.validation_dataset:
            val_dataset = resolve_dataset(client, args.validation_dataset)
            val_file_id = val_dataset.id
        else:
            val_file_id = train_dataset.id

    if not train_file_id or not val_file_id:
        raise RuntimeError(f"Unable to determine file IDs for '{dataset_identifier}'.")

    default_experiment_name = derive_experiment_name(args.base_model, dataset_label, use_lora, args)
    experiment_name = args.experiment_name or default_experiment_name

    training_kwargs = {
        "training_files": [train_file_id],
        #"validation_files": [val_file_id],
        "model": args.base_model,
        "n_epochs": args.n_epochs,
        "n_checkpoints": args.n_checkpoints,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "experiment_name": experiment_name,
        "max_length": args.max_length,
        "gradient_checkpointing": args.gradient_checkpointing,
    }
    if lora_config:
        training_kwargs["lora_config"] = lora_config
    training_config = TrainingConfig(**training_kwargs)
    infra_config = InfrastructureConfig(
        n_accel=args.n_accelerators,
        accel_type=args.accel_type,
    )

    fine_tune = client.fine_tuning.create(
        training_config=training_config,
        infrastructure_config=infra_config,
        project_id=project.id,
    )
    return fine_tune.id


def launch(
    *,
    training_file: str,
    project_id: str | None = None,
    project: str = "NIST ",
    base_model: str = "meta-llama/Llama-3.1-8B-Instruct",
    fine_tuning_mode: str = "lora",
    n_accelerators: int = INFRA_DEFAULTS["n_accel"],
    accel_type: str = INFRA_DEFAULTS["accel_type"],
    experiment_name: str | None = None,
    batch_size: int = TRAINING_DEFAULTS["batch_size"],
    n_epochs: int = TRAINING_DEFAULTS["n_epochs"],
    n_checkpoints: int = TRAINING_DEFAULTS["n_checkpoints"],
    learning_rate: float = TRAINING_DEFAULTS["learning_rate"],
    max_length: int = TRAINING_DEFAULTS["max_length"],
    gradient_checkpointing: bool = TRAINING_DEFAULTS["gradient_checkpointing"],
    lora_r: int = LORA_DEFAULTS["r"],
    lora_alpha: int = LORA_DEFAULTS["alpha"],
    validation_dataset: str | None = None,
    split_dataset: bool = False,
    train_ratio: float = DEFAULT_TRAIN_RATIO,
    split_seed: int = DEFAULT_SPLIT_SEED,
    command: str = "",
    sidecar_path: Path | None = None,
    sidecar_dir: Path | None = None,
) -> str:
    """Launch one fine-tuning job and return its job id."""
    args = argparse.Namespace(
        dataset=[training_file],
        training_files=[],
        project=project,
        project_id=project_id,
        base_model=base_model,
        fine_tuning_mode=fine_tuning_mode,
        n_accelerators=n_accelerators,
        accel_type=accel_type,
        experiment_name=experiment_name,
        batch_size=batch_size,
        n_epochs=n_epochs,
        n_checkpoints=n_checkpoints,
        learning_rate=learning_rate,
        max_length=max_length,
        gradient_checkpointing=gradient_checkpointing,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        validation_dataset=validation_dataset,
        split_dataset=split_dataset,
        train_ratio=train_ratio,
        split_seed=split_seed,
        sidecar_dir=sidecar_dir,
    )
    client = build_client()
    project_obj = resolve_project_from_args(client, args)
    job_id = launch_job(client, project_obj, args, training_file)
    write_sidecar(job_id, command, args, sidecar_path)
    return job_id


def main() -> int:
    args = parse_args()
    client = build_client()

    try:
        project = resolve_project_from_args(client, args)
    except RuntimeError as exc:
        print(exc)
        return 1

    base_model = args.base_model
    print(f"base_model='{base_model}'")

    if args.split_dataset and not (0.0 < args.train_ratio < 1.0):
        print("Train ratio must be between 0 and 1 when splitting a dataset.")
        return 1
    if args.split_dataset and args.validation_dataset:
        print("Provide either --split-dataset or --validation-dataset, not both.")
        return 1

    use_lora = args.fine_tuning_mode == "lora"
    if use_lora:
        if args.lora_r < 1 or args.lora_alpha < 1:
            print("LoRA rank and alpha must be positive integers.")
            return 1
        print(f"Running LoRA fine-tuning with r={args.lora_r}, alpha={args.lora_alpha}.")
    else:
        print("Running full fine-tuning (no LoRA adapters).")

    if args.batch_size < 1:
        print("Batch size must be at least 1.")
        return 1

    # Launch a job for each dataset
    datasets = datasets_from_args(args)
    if not datasets:
        print("Provide at least one --training-file or --dataset.")
        return 2
    print(f"\nLaunching {len(datasets)} fine-tuning job(s)...")
    launched = []
    command_str = " ".join(sys.argv)
    for i, ds in enumerate(datasets, 1):
        print(f"\n[{i}/{len(datasets)}] Dataset: {ds}")
        try:
            ft_id = launch_job(client, project, args, ds)
            print(f"  Launched: {ft_id}")
            sidecar_path = write_sidecar(ft_id, command_str, args)
            print(f"  Sidecar: {sidecar_path}")
            launched.append({"ft_id": ft_id, "dataset": ds})
        except RuntimeError as exc:
            print(f"  FAILED: {exc}")

    if not launched:
        print("\nNo jobs were launched.")
        return 1

    save_ft_ids(launched, args.sidecar_dir)

    if not args.wait:
        print(
            "\nSubmitted fine-tuning job(s). "
            "Use `sf-aug-harness monitor --ft-id <id>` to watch progress."
        )
        return 0

    # Wait for all jobs
    ft_ids = [job["ft_id"] for job in launched]
    print(f"\nMonitoring {len(ft_ids)} job(s)...")
    results = wait_for_fine_tunes(client, ft_ids)

    # Summary
    print("\n=== RESULTS ===")
    any_failed = False
    for job in launched:
        status = results.get(job["ft_id"], "unknown")
        marker = "OK" if status == "completed" else "FAIL"
        print(f"  [{marker}] {job['ft_id']} — {job['dataset']} — {status}")
        if status != "completed":
            any_failed = True

    return 1 if any_failed else 0


if __name__ == "__main__":
    sys.exit(main())
