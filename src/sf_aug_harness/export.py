from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from sf_aug_harness.state import (
    PipelineStateError,
    append_phase_run,
    default_state_path,
    load_or_create_state,
    row_id_for,
    row_id_for_raw,
    save_state,
    utc_now_iso,
)

UNEXPORTABLE_FLAG_TYPES = {
    "malformed_json",
    "not_single_turn_system_user_assistant",
    "empty_answer",
}


def default_report_path(output_path: Path) -> Path:
    return output_path.with_suffix(".report.json")


def default_audit_path(output_path: Path) -> Path:
    return output_path.with_suffix(".audit.jsonl")


def default_review_path(output_path: Path) -> Path:
    return output_path.with_suffix(".review.jsonl")


def _check_outputs(paths: list[Path], *, force: bool) -> None:
    existing = [path for path in paths if path.exists()]
    if existing and not force:
        joined = ", ".join(str(path) for path in existing)
        raise PipelineStateError(
            f"output artifact(s) already exist: {joined}; pass --force to overwrite"
        )


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    try:
        with tmp.open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    try:
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _accepted_repair(entry: dict[str, Any]) -> dict[str, Any] | None:
    repairs = entry.get("repairs")
    if not isinstance(repairs, list):
        return None
    for repair in reversed(repairs):
        if (
            isinstance(repair, dict)
            and repair.get("status") == "accepted"
            and isinstance(repair.get("repaired_answer"), str)
        ):
            return repair
    return None


def _materialize_source_row(
    row: Any,
    entry: dict[str, Any] | None,
    *,
    include_metadata: bool,
    use_repairs: bool,
) -> dict[str, Any] | None:
    if not isinstance(row, dict):
        return None
    out = json.loads(json.dumps(row))
    if entry is not None:
        repair = _accepted_repair(entry)
        messages = out.get("messages")
        if use_repairs and repair is not None and isinstance(messages, list) and len(messages) >= 3:
            assistant = messages[2]
            if isinstance(assistant, dict) and assistant.get("role") == "assistant":
                assistant["content"] = repair["repaired_answer"]
        if include_metadata:
            out["_sf"] = entry
    return out


def _audit_record(
    row_id: str, entry: dict[str, Any], *, source: str = "alignment"
) -> dict[str, Any]:
    return {
        "row_id": row_id,
        "source": source,
        "line_number": entry.get("line_number"),
        "flags": entry.get("flags", []),
        "repairs": entry.get("repairs", []),
    }


def _is_nontrivial_entry(entry: dict[str, Any]) -> bool:
    return bool(entry.get("flags")) or bool(entry.get("repairs"))


def _flag_types(entry: dict[str, Any] | None) -> set[str]:
    if entry is None:
        return set()
    flags = entry.get("flags", [])
    if not isinstance(flags, list):
        return set()
    return {
        str(flag.get("type"))
        for flag in flags
        if isinstance(flag, dict) and flag.get("type") is not None
    }


def _repair_entries(entry: dict[str, Any] | None) -> list[dict[str, Any]]:
    if entry is None:
        return []
    repairs = entry.get("repairs", [])
    if not isinstance(repairs, list):
        return []
    return [repair for repair in repairs if isinstance(repair, dict)]


def _export_hard_drop_reason(entry: dict[str, Any] | None) -> str | None:
    flags = _flag_types(entry)
    for flag_type in UNEXPORTABLE_FLAG_TYPES:
        if flag_type in flags:
            return flag_type
    return None


def _source_pipeline_state(entry: dict[str, Any] | None) -> dict[str, Any]:
    return {
        "flag": entry.get("flags", []) if isinstance(entry, dict) else [],
        "repair": entry.get("repairs", []) if isinstance(entry, dict) else [],
    }


def _addition_pipeline_state(addition: dict[str, Any], *, state_value: Any) -> dict[str, Any]:
    source = str(addition.get("source", "addition"))
    provenance = addition.get("provenance", {})
    step_state = {
        "id": addition.get("id"),
        "source": source,
        "state": state_value,
    }
    mode = addition.get("mode")
    if mode is not None:
        step_state["mode"] = mode
    if isinstance(provenance, dict):
        for key, value in provenance.items():
            if isinstance(value, (str, int, float, bool)) or value is None:
                step_state.setdefault(key, value)
    return {source: step_state}


def _parse_selector_list(raw: str | None) -> set[str]:
    if raw is None:
        return set()
    selectors = {piece.strip() for piece in raw.split(",")}
    if not selectors or "" in selectors:
        raise PipelineStateError("selector lists must be comma-separated non-empty values")
    return selectors


def _value_matches(value: Any, expected: str) -> bool:
    if isinstance(value, list):
        return any(_value_matches(item, expected) for item in value)
    return str(value) == expected


def _object_matches_key_value(obj: Any, key: str, expected: str) -> bool:
    if isinstance(obj, list):
        return any(_object_matches_key_value(item, key, expected) for item in obj)
    if not isinstance(obj, dict):
        return False
    return key in obj and _value_matches(obj[key], expected)


def _object_matches_any_value(obj: Any, expected: str) -> bool:
    if isinstance(obj, list):
        return any(_object_matches_any_value(item, expected) for item in obj)
    if isinstance(obj, dict):
        return any(_value_matches(value, expected) for value in obj.values())
    return _value_matches(obj, expected)


def _selector_matches(selector: str, pipeline_state: dict[str, Any]) -> bool:
    if selector == "all":
        return True
    parts = selector.split(":")
    if len(parts) == 2:
        step, expected = parts
        if not step or not expected:
            raise PipelineStateError(f"invalid selector: {selector!r}")
        return step in pipeline_state and _object_matches_any_value(pipeline_state[step], expected)
    if len(parts) == 3:
        step, key, expected = parts
        if not step or not key or not expected:
            raise PipelineStateError(f"invalid selector: {selector!r}")
        return step in pipeline_state and _object_matches_key_value(
            pipeline_state[step],
            key,
            expected,
        )
    raise PipelineStateError(
        f"invalid selector: {selector!r}; expected all, step:value, or step:key:value"
    )


def _validate_selector_policy(include: set[str], exclude: set[str]) -> None:
    if "all" in include and "all" in exclude:
        raise PipelineStateError("--include all and --exclude all cannot be used together")
    conflicts = (include - {"all"}) & (exclude - {"all"})
    if conflicts:
        raise PipelineStateError(
            "selectors cannot be both included and excluded: " + ", ".join(sorted(conflicts))
        )


def _included_by_policy(
    pipeline_state: dict[str, Any],
    *,
    include: set[str],
    exclude: set[str],
) -> bool:
    include_all = "all" in include
    exclude_all = "all" in exclude
    if include_all:
        selected = True
    elif exclude_all:
        selected = False
    elif include:
        selected = False
    else:
        selected = True
    if any(_selector_matches(selector, pipeline_state) for selector in include - {"all"}):
        selected = True
    if any(_selector_matches(selector, pipeline_state) for selector in exclude - {"all"}):
        selected = False
    return selected


def _normalized_text(text: str) -> str:
    return " ".join(text.strip().casefold().split())


def _row_user_question_key(row: dict[str, Any]) -> str | None:
    messages = row.get("messages")
    if not isinstance(messages, list):
        return None
    for message in messages:
        if isinstance(message, dict) and message.get("role") == "user":
            return _normalized_text(str(message.get("content") or ""))
    return None


def _row_assistant_answer_key(row: dict[str, Any]) -> str | None:
    messages = row.get("messages")
    if not isinstance(messages, list):
        return None
    for message in reversed(messages):
        if isinstance(message, dict) and message.get("role") == "assistant":
            return _normalized_text(str(message.get("content") or ""))
    return None


def _trusted_seed_match_fields(
    row: dict[str, Any],
    *,
    question_keys: set[str],
    answer_keys: set[str],
) -> list[str]:
    fields: list[str] = []
    question_key = _row_user_question_key(row)
    answer_key = _row_assistant_answer_key(row)
    if question_key and question_key in question_keys:
        fields.append("question")
    if answer_key and answer_key in answer_keys:
        fields.append("answer")
    return fields


def run_export(
    source_path: Path,
    *,
    state_path: Path | None = None,
    output_path: Path,
    report_path: Path | None = None,
    audit_path: Path | None = None,
    review_path: Path | None = None,
    include_review: bool = False,
    include_metadata: bool = False,
    include_selectors: set[str] | None = None,
    exclude_selectors: set[str] | None = None,
    no_repairs: bool = False,
    force: bool = False,
) -> dict[str, Any]:
    source_path = source_path.resolve()
    state_path = state_path or default_state_path(source_path)
    output_path = output_path.resolve()
    report_path = report_path or default_report_path(output_path)
    audit_path = audit_path or default_audit_path(output_path)
    review_path = review_path or default_review_path(output_path)
    _check_outputs([output_path, report_path, audit_path, review_path], force=force)
    include_selectors = set(include_selectors or {"all"})
    exclude_selectors = set(exclude_selectors or set())
    _validate_selector_policy(include_selectors, exclude_selectors)

    started_at = utc_now_iso()
    state = load_or_create_state(source_path, state_path)
    rows_state = state.get("rows", {})
    if not isinstance(rows_state, dict):
        raise PipelineStateError("pipeline state rows must be an object")

    train_rows: list[dict[str, Any]] = []
    audit_rows: list[dict[str, Any]] = []
    review_rows: list[dict[str, Any]] = []
    counts = {
        "source_rows_seen": 0,
        "source_rows_written": 0,
        "source_rows_review": 0,
        "source_rows_excluded": 0,
        "source_rows_malformed_skipped": 0,
        "source_rows_seed_holdout": 0,
        "source_rows_seed_question_holdout": 0,
        "source_rows_seed_answer_holdout": 0,
        "source_rows_repaired": 0,
        "additions_seen": 0,
        "additions_written": 0,
        "additions_review": 0,
        "additions_excluded": 0,
    }
    holdouts = state.get("holdouts", {})
    holdout_question_keys: set[str] = set()
    holdout_answer_keys: set[str] = set()
    if isinstance(holdouts, dict):
        raw_keys = holdouts.get("trusted_seed_question_keys", [])
        if isinstance(raw_keys, list):
            holdout_question_keys = {str(key) for key in raw_keys}
        raw_answer_keys = holdouts.get("trusted_seed_answer_keys", [])
        if isinstance(raw_answer_keys, list):
            holdout_answer_keys = {str(key) for key in raw_answer_keys}
    trusted_seed_holdout_audit: list[dict[str, Any]] = []

    with source_path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            raw = line.strip()
            if not raw:
                continue
            counts["source_rows_seen"] += 1
            try:
                row = json.loads(raw)
            except json.JSONDecodeError as exc:
                row_id = row_id_for_raw(line_number, raw)
                entry = rows_state.get(row_id, {})
                audit_rows.append(
                    {
                        "row_id": row_id,
                        "source": "alignment",
                        "line_number": line_number,
                        "export_decision": "excluded",
                        "export_reason": "malformed_json_unexportable",
                        "error": exc.msg,
                        "flags": entry.get("flags", []) if isinstance(entry, dict) else [],
                    }
                )
                counts["source_rows_excluded"] += 1
                counts["source_rows_malformed_skipped"] += 1
                continue

            row_id = row_id_for(line_number, row)
            entry = rows_state.get(row_id)
            if entry is not None and not isinstance(entry, dict):
                raise PipelineStateError(f"row state for {row_id} must be an object")
            seed_match_fields = (
                _trusted_seed_match_fields(
                    row,
                    question_keys=holdout_question_keys,
                    answer_keys=holdout_answer_keys,
                )
                if isinstance(row, dict)
                else []
            )
            if seed_match_fields:
                audit = {
                    "row_id": row_id,
                    "source": "alignment",
                    "line_number": line_number,
                    "export_decision": "excluded",
                    "export_reason": "trusted_seed_exact_match_holdout",
                    "matched_fields": seed_match_fields,
                    "warning": (
                        "Alignment source row exactly matched trusted ground-truth seed "
                        "material and was withheld. Investigate the source alignment row "
                        "for possible ground-truth leakage before training with it."
                    ),
                }
                audit_rows.append(audit)
                trusted_seed_holdout_audit.append(audit)
                counts["source_rows_excluded"] += 1
                counts["source_rows_seed_holdout"] += 1
                if "question" in seed_match_fields:
                    counts["source_rows_seed_question_holdout"] += 1
                if "answer" in seed_match_fields:
                    counts["source_rows_seed_answer_holdout"] += 1
                continue
            if entry is not None and _is_nontrivial_entry(entry):
                audit = _audit_record(row_id, entry)
                audit["pipeline_state"] = _source_pipeline_state(entry)
                drop_reason = _export_hard_drop_reason(entry)
                audit["export_decision"] = "excluded" if drop_reason else "included"
                if drop_reason:
                    audit["export_reason"] = drop_reason
                audit_rows.append(audit)

            pipeline_state = _source_pipeline_state(entry)
            policy_included = _included_by_policy(
                pipeline_state,
                include=include_selectors,
                exclude=exclude_selectors,
            )
            materialized = _materialize_source_row(
                row,
                entry,
                include_metadata=include_metadata,
                use_repairs=not no_repairs,
            )
            if materialized is None:
                counts["source_rows_excluded"] += 1
                continue
            drop_reason = _export_hard_drop_reason(entry)
            if drop_reason is not None:
                counts["source_rows_excluded"] += 1
                continue
            if not policy_included:
                if entry is None or not _is_nontrivial_entry(entry):
                    audit_rows.append(
                        {
                            "row_id": row_id,
                            "source": "alignment",
                            "line_number": line_number,
                            "export_decision": "excluded",
                            "export_reason": "selector_policy",
                            "pipeline_state": pipeline_state,
                        }
                    )
                else:
                    audit_rows[-1]["export_decision"] = "excluded"
                    audit_rows[-1]["export_reason"] = "selector_policy"
                    audit_rows[-1]["pipeline_state"] = pipeline_state
                counts["source_rows_excluded"] += 1
                continue
            if entry is not None and not no_repairs and _accepted_repair(entry) is not None:
                counts["source_rows_repaired"] += 1
            train_rows.append(materialized)
            counts["source_rows_written"] += 1

    additions = state.get("additions", [])
    if not isinstance(additions, list):
        raise PipelineStateError("pipeline state additions must be a list")
    for addition in additions:
        if not isinstance(addition, dict):
            continue
        counts["additions_seen"] += 1
        addition_id = str(addition.get("id", f"addition_{counts['additions_seen']:06d}"))
        state_value = addition.get("state", "active")
        audit_rows.append(
            {
                "row_id": addition_id,
                "source": addition.get("source", "addition"),
                "state": state_value,
                "decision": addition.get("decision", "added"),
                "provenance": addition.get("provenance", {}),
            }
        )
        pipeline_state = _addition_pipeline_state(addition, state_value=state_value)
        row = {"messages": addition.get("messages", [])}
        if include_metadata:
            row["_sf"] = addition
        if state_value == "excluded":
            counts["additions_excluded"] += 1
            audit_rows[-1]["export_decision"] = "excluded"
            audit_rows[-1]["export_reason"] = "addition_state_excluded"
            audit_rows[-1]["pipeline_state"] = pipeline_state
            continue
        if state_value == "review" and not include_review:
            counts["additions_review"] += 1
            review_rows.append({"row_id": addition_id, "row": row, "state": addition})
            audit_rows[-1]["export_decision"] = "review"
            audit_rows[-1]["export_reason"] = "addition_state_review"
            audit_rows[-1]["pipeline_state"] = pipeline_state
            continue
        if not _included_by_policy(
            pipeline_state,
            include=include_selectors,
            exclude=exclude_selectors,
        ):
            counts["additions_excluded"] += 1
            audit_rows[-1]["export_decision"] = "excluded"
            audit_rows[-1]["export_reason"] = "selector_policy"
            audit_rows[-1]["pipeline_state"] = pipeline_state
            continue
        train_rows.append(row)
        audit_rows[-1]["export_decision"] = "included"
        audit_rows[-1]["pipeline_state"] = pipeline_state
        counts["additions_written"] += 1

    report = {
        "generated_at": utc_now_iso(),
        "source_path": str(source_path),
        "state_path": str(state_path),
        "output_path": str(output_path),
        "audit_path": str(audit_path),
        "review_path": str(review_path),
        "config": {
            "include_review": include_review,
            "include_metadata": include_metadata,
            "include_selectors": sorted(include_selectors),
            "exclude_selectors": sorted(exclude_selectors),
            "no_repairs": no_repairs,
        },
        "counts": {
            **counts,
            "train_rows_written": len(train_rows),
            "audit_rows_written": len(audit_rows),
            "review_rows_written": len(review_rows),
        },
        "warnings": [],
    }
    if trusted_seed_holdout_audit:
        report["warnings"].append(
            {
                "type": "trusted_seed_exact_match_holdout",
                "severity": "high",
                "message": (
                    "Export withheld alignment source rows whose question or answer exactly "
                    "matched trusted ground-truth seed material. Review the audit file before "
                    "deciding whether those source rows are safe to train on."
                ),
                "count": len(trusted_seed_holdout_audit),
                "audit_path": str(audit_path),
            }
        )

    _write_jsonl(output_path, train_rows)
    _write_jsonl(audit_path, audit_rows)
    _write_jsonl(review_path, review_rows)
    _write_json(report_path, report)
    state.setdefault("exports", []).append(report)
    append_phase_run(
        state,
        phase="export",
        started_at=started_at,
        config=report["config"],
        counts=report["counts"],
    )
    save_state(state_path, state)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export final training JSONL from pipeline state.")
    parser.add_argument("source", type=Path, help="Path to source alignment JSONL")
    parser.add_argument("--state", type=Path, default=None, help="Pipeline state JSON path")
    parser.add_argument("--output", type=Path, required=True, help="Final training JSONL path")
    parser.add_argument("--report", type=Path, default=None, help="Export report JSON path")
    parser.add_argument("--audit", type=Path, default=None, help="Audit JSONL path")
    parser.add_argument("--review", type=Path, default=None, help="Review JSONL path")
    parser.add_argument(
        "--include-review", action="store_true", help="Include review rows in training output"
    )
    parser.add_argument(
        "--include-metadata", action="store_true", help="Include _sf metadata in training output"
    )
    parser.add_argument(
        "--include",
        default=None,
        help="Comma-separated export selectors to include. Default: all.",
    )
    parser.add_argument(
        "--exclude",
        default=None,
        help="Comma-separated export selectors to exclude. Use all for whitelist mode.",
    )
    parser.add_argument(
        "--only",
        default=None,
        help="Whitelist shorthand for --exclude all --include SELECTORS.",
    )
    parser.add_argument(
        "--no-repairs",
        action="store_true",
        help="Export original source rows instead of accepted repaired answers.",
    )
    parser.add_argument("--force", action="store_true", help="Overwrite existing output artifacts")
    args = parser.parse_args(argv)

    try:
        if args.only is not None and (args.include is not None or args.exclude is not None):
            raise PipelineStateError("--only cannot be combined with --include or --exclude")
        if args.only is not None:
            include_selectors = _parse_selector_list(args.only)
            exclude_selectors = {"all"}
        else:
            include_selectors = _parse_selector_list(args.include) or {"all"}
            exclude_selectors = _parse_selector_list(args.exclude)
        report = run_export(
            args.source,
            state_path=args.state,
            output_path=args.output,
            report_path=args.report,
            audit_path=args.audit,
            review_path=args.review,
            include_review=args.include_review,
            include_metadata=args.include_metadata,
            include_selectors=include_selectors,
            exclude_selectors=exclude_selectors,
            no_repairs=args.no_repairs,
            force=args.force,
        )
    except PipelineStateError as exc:
        print(f"error: {exc}")
        return 1

    print(f"[export] output: {args.output}")
    print(
        "[export] rows: "
        f"{report['counts']['train_rows_written']:,} written, "
        f"{report['counts']['review_rows_written']:,} review, "
        f"{report['counts']['audit_rows_written']:,} audit"
    )
    if (
        args.include is not None
        and args.only is None
        and "all" not in report["config"]["include_selectors"]
    ):
        print("[export] WARNING: --include without all is a whitelist; use --only for clarity")
    for warning in report.get("warnings", []):
        if isinstance(warning, dict):
            print(f"[export] WARNING: {warning.get('message')} ({warning.get('count')} row(s))")
    return 0
