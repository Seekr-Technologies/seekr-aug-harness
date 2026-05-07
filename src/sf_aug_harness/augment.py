from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

from sf_aug_harness.engine.augment import (
    _expand_seed,
    _normalized_seed_question,
    _row_user_question_key,
    _seed_question_keys,
    get_async_seekr_client,
    get_seekr_client,
)
from sf_aug_harness.engine.contestations import (
    ContestationsConfig,
    ContestationsReport,
)
from sf_aug_harness.engine.contestations import (
    run_contestations as _run_contestations_stage,
)
from sf_aug_harness.engine.seeds import SeedValidationError, load_seed_file
from sf_aug_harness.state import (
    PipelineStateError,
    append_phase_run,
    default_state_path,
    load_or_create_state,
    save_state,
    utc_now_iso,
)

DEFAULT_PARAPHRASE_MODEL = "openai/gpt-oss-120b"


ExpandSeedFn = Callable[..., tuple[Path, Path]]
RunContestationsFn = Callable[[Path, Path, ContestationsConfig, Any, Any], ContestationsReport]
ClientFactory = Callable[[], Any]


def _validate_positive_int(value: int, option_name: str) -> None:
    if value <= 0:
        raise PipelineStateError(f"{option_name} must be > 0")


def _validate_nonnegative_int(value: int, option_name: str) -> None:
    if value < 0:
        raise PipelineStateError(f"{option_name} must be >= 0")


def _validate_generation_counts(
    *,
    in_domain_density: int,
    adjacent_density: int,
    oos_density: int,
    fresh_oos: int,
) -> None:
    _validate_nonnegative_int(in_domain_density, "--in-domain-density")
    _validate_nonnegative_int(adjacent_density, "--adjacent-density")
    _validate_nonnegative_int(oos_density, "--oos-density")
    _validate_nonnegative_int(fresh_oos, "--fresh-oos")


def _read_generated_rows(
    path: Path, *, seed_question_keys: set[str]
) -> tuple[list[dict[str, Any]], int]:
    rows: list[dict[str, Any]] = []
    held_out = 0
    with path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            raw = line.strip()
            if not raw:
                continue
            try:
                row = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise PipelineStateError(
                    f"generated augment row {line_number}: invalid JSON: {exc.msg}"
                ) from exc
            if not isinstance(row, dict) or not isinstance(row.get("messages"), list):
                raise PipelineStateError(
                    f"generated augment row {line_number}: expected chat row with messages"
                )
            question_key = _row_user_question_key(row)
            if question_key in seed_question_keys:
                held_out += 1
                continue
            rows.append(row)
    return rows, held_out


def _seed_answer_keys(items: list[dict[str, Any]]) -> set[str]:
    return {
        key
        for item in items
        if (key := _normalized_seed_question(str(item.get("ground_truth") or "")))
    }


def _replace_holdout_keys(
    state: dict[str, Any],
    *,
    mode: str,
    source_path: Path,
    seed_question_keys: set[str],
    seed_answer_keys: set[str],
) -> int:
    holdouts = state.setdefault("holdouts", {})
    if not isinstance(holdouts, dict):
        raise PipelineStateError("pipeline state holdouts must be an object")
    sources = holdouts.setdefault("trusted_seed_sources", [])
    if not isinstance(sources, list):
        raise PipelineStateError("pipeline state holdouts.trusted_seed_sources must be a list")

    source_key = str(source_path)
    sources[:] = [
        source
        for source in sources
        if not (
            isinstance(source, dict)
            and source.get("source") == "augment"
            and source.get("mode") == mode
            and source.get("path") == source_key
        )
    ]
    sources.append(
        {
            "source": "augment",
            "mode": mode,
            "path": source_key,
            "question_keys": sorted(seed_question_keys),
            "answer_keys": sorted(seed_answer_keys),
        }
    )

    merged_questions: set[str] = set()
    merged_answers: set[str] = set()
    for source in sources:
        if not isinstance(source, dict):
            continue
        question_keys = source.get("question_keys", [])
        if not isinstance(question_keys, list):
            raise PipelineStateError("pipeline state holdout source question_keys must be a list")
        answer_keys = source.get("answer_keys", [])
        if not isinstance(answer_keys, list):
            raise PipelineStateError("pipeline state holdout source answer_keys must be a list")
        merged_questions.update(str(key) for key in question_keys)
        merged_answers.update(str(key) for key in answer_keys)
    holdouts["trusted_seed_question_keys"] = sorted(merged_questions)
    holdouts["trusted_seed_answer_keys"] = sorted(merged_answers)
    return len(merged_questions | merged_answers)


def _replace_augment_additions(
    state: dict[str, Any],
    *,
    mode: str,
    provenance_key: str,
    provenance_value: str,
    generated_rows: list[dict[str, Any]],
    provenance: dict[str, Any],
) -> None:
    additions = state.setdefault("additions", [])
    if not isinstance(additions, list):
        raise PipelineStateError("pipeline state additions must be a list")
    additions[:] = [
        addition
        for addition in additions
        if not (
            isinstance(addition, dict)
            and addition.get("source") == "augment"
            and addition.get("mode") == mode
            and isinstance(addition.get("provenance"), dict)
            and addition["provenance"].get(provenance_key) == provenance_value
        )
    ]
    digest = hashlib.sha256(f"{mode}:{provenance_value}".encode()).hexdigest()[:8]
    mode_slug = mode.replace("-", "_")
    for index, row in enumerate(generated_rows, start=1):
        additions.append(
            {
                "id": f"augment_{mode_slug}_{digest}_{index:06d}",
                "source": "augment",
                "mode": mode,
                "state": "active",
                "messages": row["messages"],
                "provenance": dict(provenance),
            }
        )


def run_ground_truth(
    source_path: Path,
    *,
    state_path: Path | None = None,
    seeds_path: Path,
    paraphrase_model: str = DEFAULT_PARAPHRASE_MODEL,
    in_domain_density: int = 100,
    adjacent_density: int = 100,
    oos_density: int = 40,
    fresh_oos: int = 200,
    expand_seed_fn: ExpandSeedFn = _expand_seed,
) -> dict[str, int]:
    source_path = source_path.resolve()
    state_path = state_path or default_state_path(source_path)
    seeds_path = seeds_path.resolve()
    started_at = utc_now_iso()
    _validate_generation_counts(
        in_domain_density=in_domain_density,
        adjacent_density=adjacent_density,
        oos_density=oos_density,
        fresh_oos=fresh_oos,
    )
    try:
        seed_items = load_seed_file(seeds_path)
    except SeedValidationError as exc:
        raise PipelineStateError(str(exc)) from exc
    seed_question_keys = _seed_question_keys(seed_items)
    seed_answer_keys = _seed_answer_keys(seed_items)

    state = load_or_create_state(source_path, state_path)
    tmp_dir: Path | None = None
    try:
        generated_path, tmp_dir = expand_seed_fn(
            seeds_path,
            paraphrase_model=paraphrase_model,
            in_domain_density=in_domain_density,
            adjacent_density=adjacent_density,
            oos_density=oos_density,
            fresh_oos=fresh_oos,
        )
        generated_rows, generated_seed_holdout = _read_generated_rows(
            generated_path,
            seed_question_keys=seed_question_keys,
        )
    finally:
        if tmp_dir is not None:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    holdout_count = _replace_holdout_keys(
        state,
        mode="ground-truth",
        source_path=seeds_path,
        seed_question_keys=seed_question_keys,
        seed_answer_keys=seed_answer_keys,
    )
    provenance = {
        "seed_path": str(seeds_path),
        "seed_count": len(seed_items),
        "paraphrase_model": paraphrase_model,
        "in_domain_density": in_domain_density,
        "adjacent_density": adjacent_density,
        "oos_density": oos_density,
        "fresh_oos": fresh_oos,
    }
    _replace_augment_additions(
        state,
        mode="ground-truth",
        provenance_key="seed_path",
        provenance_value=str(seeds_path),
        generated_rows=generated_rows,
        provenance=provenance,
    )

    counts = {
        "seed_rows": len(seed_items),
        "seed_holdouts_total": holdout_count,
        "seed_question_holdouts_total": len(seed_question_keys),
        "seed_answer_holdouts_total": len(seed_answer_keys),
        "generated_rows_read": len(generated_rows) + generated_seed_holdout,
        "generated_rows_added": len(generated_rows),
        "generated_seed_holdout": generated_seed_holdout,
    }
    append_phase_run(
        state,
        phase="augment",
        started_at=started_at,
        config={"mode": "ground-truth", **provenance},
        counts=counts,
    )
    save_state(state_path, state)
    return counts


def _contestations_report_payload(
    report: ContestationsReport,
    *,
    include_judge_agent_id: bool = False,
) -> dict[str, Any]:
    payload = asdict(report)
    if not include_judge_agent_id:
        payload.pop("judge_agent_id", None)
    return payload


def _record_contestations_report(
    state: dict[str, Any],
    *,
    contestations_path: Path,
    report: ContestationsReport,
    config: dict[str, Any],
) -> None:
    reports = state.setdefault("contestations_reports", [])
    if not isinstance(reports, list):
        raise PipelineStateError("pipeline state contestations_reports must be a list")
    path_key = str(contestations_path)
    reports[:] = [
        item
        for item in reports
        if not (
            isinstance(item, dict)
            and item.get("source") == "augment"
            and item.get("mode") == "contestations"
            and item.get("contestations_path") == path_key
        )
    ]
    reports.append(
        {
            "source": "augment",
            "mode": "contestations",
            "contestations_path": path_key,
            "config": config,
            "report": _contestations_report_payload(
                report,
                include_judge_agent_id=bool(
                    config.get("keep_judge") or config.get("judge_agent_id")
                ),
            ),
        }
    )


def run_contestations_augment(
    source_path: Path,
    *,
    state_path: Path | None = None,
    contestations_path: Path,
    agent_id: str,
    paraphrase_model: str = DEFAULT_PARAPHRASE_MODEL,
    in_domain_density: int = 100,
    adjacent_density: int = 100,
    oos_density: int = 40,
    fresh_oos: int = 200,
    judge_model: str = "Qwen/Qwen2.5-72B-Instruct",
    judge_agent_id: str | None = None,
    keep_judge: bool = False,
    judge_top_k: int | None = None,
    draft_candidates: int = 3,
    max_revisions: int = 5,
    judge_retries: int = 5,
    judge_deploy_timeout: int = 600,
    judge_reasoning_effort: str = "performance_optimized",
    concurrency: int = 2,
    async_mode: bool = False,
    expand_seed_fn: ExpandSeedFn = _expand_seed,
    run_contestations_fn: RunContestationsFn = _run_contestations_stage,
    sync_client_factory: ClientFactory = get_seekr_client,
    async_client_factory: ClientFactory = get_async_seekr_client,
) -> dict[str, Any]:
    source_path = source_path.resolve()
    state_path = state_path or default_state_path(source_path)
    contestations_path = contestations_path.resolve()
    if not contestations_path.exists():
        raise PipelineStateError(f"contestations file not found: {contestations_path}")
    started_at = utc_now_iso()
    _validate_generation_counts(
        in_domain_density=in_domain_density,
        adjacent_density=adjacent_density,
        oos_density=oos_density,
        fresh_oos=fresh_oos,
    )
    if judge_top_k is not None:
        _validate_positive_int(judge_top_k, "--judge-top-k")
    _validate_positive_int(draft_candidates, "--draft-candidates")
    _validate_nonnegative_int(max_revisions, "--max-revisions")
    _validate_positive_int(judge_retries, "--judge-retries")
    _validate_positive_int(judge_deploy_timeout, "--judge-deploy-timeout")
    _validate_positive_int(concurrency, "--concurrency")
    state = load_or_create_state(source_path, state_path)
    cfg = ContestationsConfig(
        drafter_agent_id=agent_id,
        judge_model=judge_model,
        judge_agent_id=judge_agent_id,
        keep_judge=keep_judge,
        judge_top_k=judge_top_k,
        draft_candidates=draft_candidates,
        max_revisions=max_revisions,
        judge_retries=judge_retries,
        judge_reasoning_effort=judge_reasoning_effort,
        judge_deploy_timeout_sec=judge_deploy_timeout,
        concurrency=concurrency,
        async_mode=async_mode,
    )
    contestations_config = {
        "agent_id": agent_id,
        "judge_model": judge_model,
        "judge_agent_id": judge_agent_id,
        "keep_judge": keep_judge,
        "judge_top_k": judge_top_k,
        "draft_candidates": draft_candidates,
        "max_revisions": max_revisions,
        "judge_retries": judge_retries,
        "judge_deploy_timeout": judge_deploy_timeout,
        "judge_reasoning_effort": judge_reasoning_effort,
        "concurrency": concurrency,
        "async_mode": async_mode,
    }

    with tempfile.TemporaryDirectory(prefix="sf-aug-contestations-") as temp_dir:
        stage_output = Path(temp_dir) / "contestations.jsonl"
        try:
            report = run_contestations_fn(
                contestations_path,
                stage_output,
                cfg,
                sync_client_factory(),
                async_client_factory(),
            )
        except (OSError, ValueError, RuntimeError) as exc:
            raise PipelineStateError(f"contestations correction failed: {exc}") from exc

        _record_contestations_report(
            state,
            contestations_path=contestations_path,
            report=report,
            config=contestations_config,
        )
        if report.n_ok == 0:
            counts = {
                "contestation_rows": report.n_rows,
                "contestation_rows_accepted": report.n_ok,
                "contestation_rows_rejected": report.n_rows - report.n_ok,
                "generated_rows_read": 0,
                "generated_rows_added": 0,
                "generated_seed_holdout": 0,
            }
            if keep_judge or judge_agent_id:
                counts["judge_agent_id"] = report.judge_agent_id
            append_phase_run(
                state,
                phase="augment",
                started_at=started_at,
                config={"mode": "contestations", **contestations_config},
                counts=counts,
            )
            save_state(state_path, state)
            message = (
                "contestations produced no accepted corrected rows; not running seed expansion"
            )
            if keep_judge or judge_agent_id:
                message = f"{message}; judge_agent_id={report.judge_agent_id}"
            raise PipelineStateError(message)

        corrected_seed_path = stage_output.with_suffix(".corrected_seed.jsonl")
        try:
            seed_items = load_seed_file(corrected_seed_path)
        except SeedValidationError as exc:
            raise PipelineStateError(str(exc)) from exc
        seed_question_keys = _seed_question_keys(seed_items)
        seed_answer_keys = _seed_answer_keys(seed_items)
        tmp_dir: Path | None = None
        try:
            generated_path, tmp_dir = expand_seed_fn(
                corrected_seed_path,
                paraphrase_model=paraphrase_model,
                in_domain_density=in_domain_density,
                adjacent_density=adjacent_density,
                oos_density=oos_density,
                fresh_oos=fresh_oos,
            )
            generated_rows, generated_seed_holdout = _read_generated_rows(
                generated_path,
                seed_question_keys=seed_question_keys,
            )
        finally:
            if tmp_dir is not None:
                shutil.rmtree(tmp_dir, ignore_errors=True)

    holdout_count = _replace_holdout_keys(
        state,
        mode="contestations",
        source_path=contestations_path,
        seed_question_keys=seed_question_keys,
        seed_answer_keys=seed_answer_keys,
    )
    provenance = {
        "contestations_path": str(contestations_path),
        "corrected_seed_count": len(seed_items),
        "paraphrase_model": paraphrase_model,
        "in_domain_density": in_domain_density,
        "adjacent_density": adjacent_density,
        "oos_density": oos_density,
        "fresh_oos": fresh_oos,
    }
    _replace_augment_additions(
        state,
        mode="contestations",
        provenance_key="contestations_path",
        provenance_value=str(contestations_path),
        generated_rows=generated_rows,
        provenance=provenance,
    )
    counts = {
        "contestation_rows": report.n_rows,
        "contestation_rows_accepted": report.n_ok,
        "contestation_rows_rejected": report.n_rows - report.n_ok,
        "corrected_seed_rows": len(seed_items),
        "seed_holdouts_total": holdout_count,
        "seed_question_holdouts_total": len(seed_question_keys),
        "seed_answer_holdouts_total": len(seed_answer_keys),
        "generated_rows_read": len(generated_rows) + generated_seed_holdout,
        "generated_rows_added": len(generated_rows),
        "generated_seed_holdout": generated_seed_holdout,
    }
    if keep_judge or judge_agent_id:
        counts["judge_agent_id"] = report.judge_agent_id
    append_phase_run(
        state,
        phase="augment",
        started_at=started_at,
        config={"mode": "contestations", **contestations_config, **provenance},
        counts=counts,
    )
    save_state(state_path, state)
    return counts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Add generated augmentation rows to pipeline state."
    )
    subparsers = parser.add_subparsers(dest="mode", required=True)
    gt = subparsers.add_parser("ground-truth", help="Generate additions from ground-truth seeds")
    gt.add_argument("source", type=Path, help="Path to source alignment JSONL")
    gt.add_argument("--state", type=Path, default=None, help="Pipeline state JSON path")
    gt.add_argument("--seeds", type=Path, required=True, help="Ground-truth seed JSON/JSONL")
    gt.add_argument("--paraphrase-model", default=DEFAULT_PARAPHRASE_MODEL)
    gt.add_argument("--in-domain-density", type=int, default=100)
    gt.add_argument("--adjacent-density", type=int, default=100)
    gt.add_argument("--oos-density", type=int, default=40)
    gt.add_argument("--fresh-oos", type=int, default=200)
    contest = subparsers.add_parser(
        "contestations", help="Generate additions from contestation corrections"
    )
    contest.add_argument("source", type=Path, help="Path to source alignment JSONL")
    contest.add_argument("--state", type=Path, default=None, help="Pipeline state JSON path")
    contest.add_argument(
        "--contestations", type=Path, required=True, help="Contestations JSON/JSONL"
    )
    contest.add_argument("--agent-id", required=True, help="SeekrFlow drafter agent ID")
    contest.add_argument("--paraphrase-model", default=DEFAULT_PARAPHRASE_MODEL)
    contest.add_argument("--in-domain-density", type=int, default=100)
    contest.add_argument("--adjacent-density", type=int, default=100)
    contest.add_argument("--oos-density", type=int, default=40)
    contest.add_argument("--fresh-oos", type=int, default=200)
    contest.add_argument("--judge-model", default="Qwen/Qwen2.5-72B-Instruct")
    contest.add_argument(
        "--judge-agent-id",
        default=None,
        help="Reuse an existing judge agent instead of creating a temporary judge",
    )
    contest.add_argument(
        "--keep-judge",
        action="store_true",
        help="Keep a temporary judge created by this run and print its agent id",
    )
    contest.add_argument("--judge-top-k", type=int, default=None)
    contest.add_argument("--draft-candidates", type=int, default=3)
    contest.add_argument("--max-revisions", type=int, default=5)
    contest.add_argument("--judge-retries", type=int, default=5)
    contest.add_argument("--judge-deploy-timeout", type=int, default=600)
    contest.add_argument("--judge-reasoning-effort", default="performance_optimized")
    contest.add_argument("--concurrency", type=int, default=2)
    contest.add_argument("--async-mode", action="store_true")
    args = parser.parse_args(argv)

    if args.mode == "ground-truth":
        try:
            counts = run_ground_truth(
                args.source,
                state_path=args.state,
                seeds_path=args.seeds,
                paraphrase_model=args.paraphrase_model,
                in_domain_density=args.in_domain_density,
                adjacent_density=args.adjacent_density,
                oos_density=args.oos_density,
                fresh_oos=args.fresh_oos,
            )
        except PipelineStateError as exc:
            print(f"error: {exc}")
            return 1
        state_path = args.state or default_state_path(args.source.resolve())
        print(f"[augment] state: {state_path}")
        print(
            "[augment] ground-truth additions: "
            f"{counts['generated_rows_added']:,} "
            f"(seed_rows={counts['seed_rows']:,})"
        )
        return 0
    if args.mode == "contestations":
        try:
            counts = run_contestations_augment(
                args.source,
                state_path=args.state,
                contestations_path=args.contestations,
                agent_id=args.agent_id,
                paraphrase_model=args.paraphrase_model,
                in_domain_density=args.in_domain_density,
                adjacent_density=args.adjacent_density,
                oos_density=args.oos_density,
                fresh_oos=args.fresh_oos,
                judge_model=args.judge_model,
                judge_agent_id=args.judge_agent_id,
                keep_judge=args.keep_judge,
                judge_top_k=args.judge_top_k,
                draft_candidates=args.draft_candidates,
                max_revisions=args.max_revisions,
                judge_retries=args.judge_retries,
                judge_deploy_timeout=args.judge_deploy_timeout,
                judge_reasoning_effort=args.judge_reasoning_effort,
                concurrency=args.concurrency,
                async_mode=args.async_mode,
            )
        except PipelineStateError as exc:
            print(f"error: {exc}")
            return 1
        state_path = args.state or default_state_path(args.source.resolve())
        print(f"[augment] state: {state_path}")
        if args.judge_agent_id:
            print(f"[augment] reused judge agent: {args.judge_agent_id}")
        elif args.keep_judge and counts.get("judge_agent_id"):
            print(f"[augment] kept judge agent: {counts['judge_agent_id']}")
        print(
            "[augment] contestations additions: "
            f"{counts['generated_rows_added']:,} "
            f"(accepted={counts['contestation_rows_accepted']:,})"
        )
        return 0

    parser.error(f"unsupported augment mode: {args.mode}")
