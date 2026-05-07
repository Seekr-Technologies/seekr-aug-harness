# SeekrFlow Augmentation Harness

CLI package for improving alignment-generated chat fine-tuning datasets. The
main workflow is a stateful quality pipeline: profile the input, flag weak rows,
record repairs, add mixins or generated augmentation rows, then export a
train-ready JSONL.

## Install

From a local clone:

```bash
uv sync
uv run sf-aug-harness --help
```

Run directly from a git repo with `uvx`:

```bash
uvx --from git+https://github.com/<org>/<repo>.git sf-aug-harness --help
```

Pin a branch, tag, or commit with `@ref`:

```bash
uvx --from git+https://github.com/<org>/<repo>.git@main sf-aug-harness --help
```

For local staging before publishing:

```bash
uvx --from /path/to/sf-aug-harness sf-aug-harness --help
```

Set your API key before live workflows that call SeekrFlow:

```bash
export SEEKR_API_KEY="..."
```

## Development

Install the local environment and Git hooks from a clone:

```bash
uv sync
uv run pre-commit install
```

The installed hooks run Ruff formatting/lint fixes and repository hygiene
checks before commits. The pre-push hook runs the test suite. To run the same
checks manually:

```bash
uv run pre-commit run --all-files
uv run pytest
```

## Core Workflow: Quality Pipeline

The source JSONL is treated as immutable. Pipeline phases write decisions and
additions into a sidecar state file, and only `export` materializes the final
training file.

```bash
SOURCE=alignment.jsonl
STATE=alignment.pipeline.json

# 1. Inspect the input without changing anything.
uv run sf-aug-harness profile "$SOURCE" \
  --state "$STATE"

# 2. Flag quality issues. Semantic dedupe is opt-in because it calls embeddings.
uv run sf-aug-harness flag "$SOURCE" \
  --state "$STATE" \
  --checks short,vague,exact-dupe

# Optional embedding-based near-duplicate pass.
uv run sf-aug-harness flag "$SOURCE" \
  --state "$STATE" \
  --checks semantic-dupe \
  --dedupe-threshold 0.995

# 3. Repair only the flags the harness can safely attempt today.
uv run sf-aug-harness repair "$SOURCE" \
  --state "$STATE" \
  --steps short

# 4. Optionally add external behavior examples.
uv run sf-aug-harness mixin "$SOURCE" \
  --state "$STATE" \
  --mixin examples/mixin_sample.jsonl \
  --max-rows 25

# 5. Optionally add generated rows from reviewed ground-truth seeds.
uv run sf-aug-harness augment ground-truth "$SOURCE" \
  --state "$STATE" \
  --seeds ground_truth.jsonl \
  --in-domain-density 1 \
  --adjacent-density 1 \
  --oos-density 1 \
  --fresh-oos 0

# 6. Export the materialized training set.
uv run sf-aug-harness export "$SOURCE" \
  --state "$STATE" \
  --output train.jsonl
```

`export` uses accepted repairs by default, includes active mixin and augment
additions, and writes report/audit sidecars. Use selectors to change inclusion
policy:

```bash
# Include everything except semantic duplicate candidates.
uv run sf-aug-harness export "$SOURCE" \
  --state "$STATE" \
  --output train.jsonl \
  --include all \
  --exclude flag:semantic_duplicate_candidate

# Export only accepted repairs.
uv run sf-aug-harness export "$SOURCE" \
  --state "$STATE" \
  --output repaired-only.jsonl \
  --only repair:accepted

# Export original source answers instead of accepted repairs.
uv run sf-aug-harness export "$SOURCE" \
  --state "$STATE" \
  --output train-originals.jsonl \
  --no-repairs
```

Selector format is intentionally small: `all`, `step:value`, and
`step:key:value`. Common examples are `flag:short_answer`,
`repair:status:accepted`, `augment:mode:ground-truth`, and
`mixin:kind:local_jsonl`.

## Local Smoke Test Examples

The `examples/` directory contains generic toy fixtures:

- `examples/base_sample.jsonl`: small alignment-style chat dataset.
- `examples/ground_truth_sample.json`: reviewed seed questions.
- `examples/contestations_sample.jsonl`: contestation rows.
- `examples/mixin_sample.jsonl`: external general-instruction chat examples.
- `examples/docs_sample.md`: tiny source document for setting up a test drafter.

You can run the no-API phases immediately after cloning:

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

API smoke with generation and contestations:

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

If you already have a reusable judge agent, add `--judge-agent-id agent-YYYYYYYY`
to the contestations command.

## Commands

- `sf-aug-harness` prints help.
- `sf-aug-harness --version` prints the installed package version.
- `sf-aug-harness profile ...` profiles the source into pipeline state.
- `sf-aug-harness flag ...` records row-level quality flags.
- `sf-aug-harness repair ...` records accepted/rejected repairs.
- `sf-aug-harness mixin ...` adds external chat examples to pipeline state.
- `sf-aug-harness augment ground-truth ...` adds generated GT rows to pipeline state.
- `sf-aug-harness augment contestations ...` corrects contestations, then adds generated rows to pipeline state.
- `sf-aug-harness export ...` writes the final train JSONL plus audit/report sidecars.
- `sf-aug-harness finetune ...` submits fine-tuning jobs and writes sidecars under `.sf-aug-harness/jobs/`.
- `sf-aug-harness monitor ...` fetches fine-tuning metrics and renders plots.
- `tools/check_agent.py` verifies that a drafter agent is active and has FileSearch.

See `HARNESS.md` for the full CLI reference.

Local runtime state defaults to `.sf-aug-harness/` in the current working
directory. Set `SFAUG_HARNESS_STATE_DIR` to move caches, debug dumps, and
fine-tune job sidecars elsewhere.
