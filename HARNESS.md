# SeekrFlow Augmentation Harness CLI Reference

`sf-aug-harness` improves alignment-generated chat datasets and produces
fine-tuning-ready JSONL for SeekrFlow. The primary workflow is now a stateful
quality pipeline:

- `sf-aug-harness profile` observes the source dataset.
- `sf-aug-harness flag` records row-level quality signals.
- `sf-aug-harness repair` records accepted/rejected repair attempts.
- `sf-aug-harness mixin` adds external behavior examples.
- `sf-aug-harness augment ground-truth` adds generated rows from reviewed seeds.
- `sf-aug-harness augment contestations` corrects contestations, then adds generated rows.
- `sf-aug-harness export` materializes the final train JSONL.

Fine-tuning utilities remain available:

- `sf-aug-harness finetune` launches fine-tuning jobs.
- `sf-aug-harness monitor` plots fine-tuning metrics.

Running `sf-aug-harness` with no arguments prints CLI help.
Run `sf-aug-harness --version` to print the installed package version.

## Requirements

- Python 3.13+
- `uv`
- `SEEKR_API_KEY` in the environment or `.env` for workflows that call SeekrFlow
- A base training dataset in JSONL chat format
- A deployed drafter agent with FileSearch for contestations augmentation

No-API phases include `profile`, deterministic `flag` checks, `mixin`, and
`export`. API credentials are needed for semantic dedupe embeddings,
model-based `repair`, augmentation generation, contestations correction, and
fine-tuning.

## Install and Run

From a local clone:

```bash
uv sync
uv run sf-aug-harness --help
```

Run directly from a git repo without cloning:

```bash
uvx --from git+https://github.com/<org>/<repo>.git sf-aug-harness --help
```

Pin a branch, tag, or commit with `@ref`:

```bash
uvx --from git+https://github.com/<org>/<repo>.git@main sf-aug-harness --help
```

For local staging:

```bash
uvx --from /path/to/sf-aug-harness sf-aug-harness --help
```

## Development Checks

From a local clone, install dependencies and Git hooks:

```bash
uv sync
uv run pre-commit install
```

The pre-commit hooks run Ruff formatting/lint fixes plus basic file hygiene
checks. The pre-push hook runs `uv run pytest`. Run the same checks manually
with:

```bash
uv run pre-commit run --all-files
uv run pytest
```

## Recommended Pipeline

The source JSONL is immutable. Pipeline phases accumulate observations, flags,
repairs, and additions in one state file. `export` is the only phase that writes
the final training JSONL.

```bash
SOURCE=alignment.jsonl
STATE=alignment.pipeline.json

uv run sf-aug-harness profile "$SOURCE" \
  --state "$STATE"

uv run sf-aug-harness flag "$SOURCE" \
  --state "$STATE" \
  --checks short,vague,exact-dupe

uv run sf-aug-harness repair "$SOURCE" \
  --state "$STATE" \
  --steps short

uv run sf-aug-harness mixin "$SOURCE" \
  --state "$STATE" \
  --mixin examples/mixin_sample.jsonl \
  --max-rows 25

uv run sf-aug-harness augment ground-truth "$SOURCE" \
  --state "$STATE" \
  --seeds ground_truth.jsonl \
  --in-domain-density 1 \
  --adjacent-density 1 \
  --oos-density 1 \
  --fresh-oos 0

uv run sf-aug-harness export "$SOURCE" \
  --state "$STATE" \
  --output train.jsonl
```

Optional phases can be skipped. For example, if there are no reviewed seeds,
omit `augment ground-truth`; if there is no external behavior set, omit
`mixin`.

For near-duplicate review, run semantic dedupe explicitly:

```bash
uv run sf-aug-harness flag "$SOURCE" \
  --state "$STATE" \
  --checks semantic-dupe \
  --dedupe-threshold 0.995
```

Semantic dedupe flags candidates; it does not remove them. Exclusion happens
only at `export`.

## Pipeline Commands

### `profile`

Purpose: inspect an alignment JSONL and write profile summaries into pipeline
state. It does not flag, repair, add, or remove rows.

```bash
uv run sf-aug-harness profile alignment.jsonl \
  --state alignment.pipeline.json \
  --sample-limit 5
```

Useful fields include malformed row counts, invalid chat-shape counts, empty
assistant answers, short-answer candidates, vague-answer candidates, exact
duplicates, and answer-length distribution.

### `flag`

Purpose: annotate source rows with quality signals. It never changes row text
and never removes rows.

```bash
uv run sf-aug-harness flag alignment.jsonl \
  --state alignment.pipeline.json \
  --checks short,vague,exact-dupe
```

Supported checks:

- `malformed`: JSONL rows that cannot be decoded.
- `chat-shape`: rows that are not canonical single-turn
  `[system, user, assistant]` chats.
- `empty-answer`: empty assistant answers.
- `short`: assistant answers shorter than `--min-answer-chars` default `25`.
- `vague`: known vague-answer phrase candidates.
- `exact-dupe`: exact duplicate source rows.
- `semantic-dupe`: embedding-based near-duplicate candidates.

Semantic dedupe uses `--embed-model`, `--batch-size`, `--concurrency`, and
`--dedupe-threshold`. It writes cache/checkpoint artifacts under
`.sf-aug-harness/cache/` and records cache-hit information in phase counts.

### `repair`

Purpose: attempt requested model-based repairs and record the result. It does
not overwrite the source file. Export later decides whether accepted repairs are
materialized.

```bash
uv run sf-aug-harness repair alignment.jsonl \
  --state alignment.pipeline.json \
  --steps short
```

Currently implemented repair step:

- `short`: ask a drafter to expand a too-short assistant answer, then ask a
  judge whether the rewrite preserves the original meaning and avoids new facts.

Rows with unhandled flags are left alone. Rejected or failed repairs remain in
state for audit; the original row is still available to export policy.

### `mixin`

Purpose: add external chat examples as additions in pipeline state. This is
additive; it does not edit the source file.

```bash
uv run sf-aug-harness mixin alignment.jsonl \
  --state alignment.pipeline.json \
  --mixin examples/mixin_sample.jsonl \
  --max-rows 25 \
  --seed 13
```

Use `--ratio` to cap mixin rows relative to source size, `--max-rows` for an
absolute cap, and `--seed` for deterministic sampling.

## Local Smoke Test Examples

The `examples/` directory contains generic toy fixtures:

- `examples/base_sample.jsonl`: small alignment-style chat dataset.
- `examples/ground_truth_sample.json`: reviewed seed questions.
- `examples/contestations_sample.jsonl`: contestation rows.
- `examples/mixin_sample.jsonl`: external general-instruction chat examples.
- `examples/docs_sample.md`: tiny source document for setting up a test drafter.

No-API smoke:

```bash
uv run sf-aug-harness profile examples/base_sample.jsonl \
  --state /tmp/sf-aug-example.pipeline.json

uv run sf-aug-harness flag examples/base_sample.jsonl \
  --state /tmp/sf-aug-example.pipeline.json \
  --checks short,exact-dupe

uv run sf-aug-harness mixin examples/base_sample.jsonl \
  --state /tmp/sf-aug-example.pipeline.json \
  --mixin examples/mixin_sample.jsonl \
  --max-rows 2

uv run sf-aug-harness export examples/base_sample.jsonl \
  --state /tmp/sf-aug-example.pipeline.json \
  --output /tmp/sf-aug-example.train.jsonl \
  --force
```

API smoke with generation:

```bash
uv run sf-aug-harness repair examples/base_sample.jsonl \
  --state /tmp/sf-aug-example.pipeline.json \
  --steps short \
  --concurrency 1

uv run sf-aug-harness augment ground-truth examples/base_sample.jsonl \
  --state /tmp/sf-aug-example.pipeline.json \
  --seeds examples/ground_truth_sample.json \
  --in-domain-density 1 \
  --adjacent-density 1 \
  --oos-density 1 \
  --fresh-oos 0

uv run sf-aug-harness augment contestations examples/base_sample.jsonl \
  --state /tmp/sf-aug-example.pipeline.json \
  --contestations examples/contestations_sample.jsonl \
  --agent-id agent-XXXXXXXX \
  --draft-candidates 1 \
  --max-revisions 1 \
  --concurrency 1 \
  --in-domain-density 1 \
  --adjacent-density 1 \
  --oos-density 1 \
  --fresh-oos 0

uv run sf-aug-harness export examples/base_sample.jsonl \
  --state /tmp/sf-aug-example.pipeline.json \
  --output /tmp/sf-aug-example.train.jsonl \
  --force
```

Use `--judge-agent-id agent-YYYYYYYY` when you already have a reusable judge.

### `augment ground-truth`

Purpose: generate additions from reviewed ground-truth seeds and store them in
pipeline state.

```bash
uv run sf-aug-harness augment ground-truth alignment.jsonl \
  --state alignment.pipeline.json \
  --seeds ground_truth.jsonl \
  --in-domain-density 1 \
  --adjacent-density 1 \
  --oos-density 1 \
  --fresh-oos 0
```

Generated rows are additions with `source: "augment"` and
`mode: "ground-truth"`. Trusted seed question and answer keys are stored as
holdouts so export can loudly withhold exact source question or answer matches.

### `augment contestations`

Purpose: use a drafter and judge to convert contestations into corrected seeds,
then pass accepted corrections through the same ground-truth augmentation path.

```bash
uv run sf-aug-harness augment contestations alignment.jsonl \
  --state alignment.pipeline.json \
  --contestations contestations.jsonl \
  --agent-id agent-XXXXXXXX \
  --draft-candidates 1 \
  --max-revisions 1 \
  --in-domain-density 1 \
  --adjacent-density 1 \
  --oos-density 1 \
  --fresh-oos 0
```

Useful contestation options:

- `--agent-id AGENT_ID` is the drafter agent.
- `--judge-agent-id AGENT_ID` reuses an existing judge.
- `--keep-judge` keeps a newly created judge and prints its ID for reuse.
- `--judge-model MODEL` sets the judge model.
- `--draft-candidates N`, `--max-revisions N`, and `--judge-retries N` control
  correction depth.
- `--concurrency N` and `--async-mode` control concurrent contestation work.

Accepted corrections become generated additions with `source: "augment"` and
`mode: "contestations"`. Rejected/degraded/judge-unavailable rows stay in the
phase report and are not converted into additions.

## Pipeline Export Policy

The pipeline `export` command materializes rows from pipeline state. By default
it behaves like:

```bash
uv run sf-aug-harness export input.jsonl \
  --state input.pipeline.json \
  --output train.jsonl \
  --include all
```

`--include` and `--exclude` are set operations over simple row selectors:

```bash
# Exclude semantic duplicate candidates while including everything else.
uv run sf-aug-harness export input.jsonl \
  --state input.pipeline.json \
  --output train.jsonl \
  --include all \
  --exclude flag:semantic_duplicate_candidate

# Whitelist: include only accepted repairs.
uv run sf-aug-harness export input.jsonl \
  --state input.pipeline.json \
  --output repaired-only.jsonl \
  --exclude all \
  --include repair:accepted

# Shorthand for --exclude all --include flag:short_answer.
uv run sf-aug-harness export input.jsonl \
  --state input.pipeline.json \
  --output short-only.jsonl \
  --only flag:short_answer
```

Selectors are intentionally small:

- `all` matches every export candidate.
- `step:value` matches any top-level value inside that pipeline step.
- `step:key:value` matches a specific top-level field inside that pipeline
  step.

For source rows, export exposes `flag` and `repair` step metadata from row
state. For additions, export exposes the addition's `source` as the step name
(`augment` or `mixin`) and includes scalar provenance fields such as `kind`,
`fresh_oos`, and `max_rows`.

Examples:

- `flag:short_answer`
- `flag:type:semantic_duplicate_candidate`
- `repair:accepted`
- `repair:status:accepted`
- `repair:type:short_answer`
- `augment:mode:contestations`
- `mixin:kind:local_jsonl`

Accepted repairs are used by default when a repaired source row is exported.
Pass `--no-repairs` to export original source answers instead. Hard-invalid
rows and trusted seed holdouts are still withheld even if selected.

This export selector layer is deliberately not a query language. For more
advanced slicing, inspect the pipeline state and audit JSONL with `jq`, Python,
or another data tool, then export or post-process from those artifacts.

## Fine-Tune

Submit one or more fine-tuning jobs and return immediately:

```bash
uv run sf-aug-harness finetune \
  --training-file augmented.jsonl \
  --project-id proj-XXXXXXXX \
  --base-model meta-llama/Llama-3.1-8B-Instruct
```

`--training-file` may be passed multiple times. `--dataset` is also accepted
and may contain one or more local paths or Seekr dataset identifiers. Each
dataset launches a separate fine-tuning job.

Useful flags:

- `--project-id PROJECT_ID` skips project-name lookup or creation.
- `--project PROJECT` selects or creates by project name when `--project-id` is omitted.
- `--fine-tuning-mode lora|full` defaults to `lora`.
- `--n-accelerators N` and `--accel-type TYPE` set infrastructure.
- `--batch-size`, `--n-epochs`, `--n-checkpoints`, `--learning-rate`, and `--max-length` set training hyperparameters.
- `--split-dataset` splits a local dataset into train and validation files before upload.
- `--validation-dataset DATASET` supplies validation data directly.
- `--gradient-checkpointing` and `--no-gradient-checkpointing` toggle checkpointing.
- `--lora-r` and `--lora-alpha` configure LoRA.
- `--wait` blocks until terminal status.
- `--sidecar-dir DIR` overrides the sidecar directory.

Each submitted job writes `.sf-aug-harness/jobs/<job_id>.json` with the job ID,
command, hyperparameters, model, project, and infrastructure settings. The
latest submitted job list is written to `.sf-aug-harness/jobs/ft_job_ids.json`
so `monitor` can find recent jobs without extra flags.

## Monitor

```bash
uv run sf-aug-harness monitor --ft-id ft-XXXXXXXX
```

If `--ft-id` is omitted, `monitor` reads job IDs from
`.sf-aug-harness/jobs/ft_job_ids.json` or `SEEKR_FINE_TUNE_ID`.

Use `--sidecar-dir DIR` when fine-tune sidecars were written somewhere else:

```bash
uv run sf-aug-harness monitor --sidecar-dir /path/to/jobs
```

Metrics plots are written under `plots/`.

## Local Runtime State

Tool-owned runtime state defaults to `.sf-aug-harness/` in the current working
directory. Set `SFAUG_HARNESS_STATE_DIR` to choose a different location.

- `.sf-aug-harness/jobs/` stores fine-tune launch sidecars and `ft_job_ids.json`.
- `.sf-aug-harness/cache/` stores resumable internal checkpoints and semantic dedupe caches.
- `.sf-aug-harness/debug/` stores debug-only span dumps when debug paths are used.

Augmentation dataset artifacts stay next to the explicit `--output` path
because they are part of the requested output set.

## No TUI

```bash
uv run sf-aug-harness
```

This command prints CLI help. The previous Textual prototype is not part of this
branch; any future TUI should be rebuilt around the pipeline phase commands
instead of the old monolithic command-builder flow.
