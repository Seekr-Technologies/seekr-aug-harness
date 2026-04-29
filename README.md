# SeekrFlow Augmentation Harness

Client-facing CLI package for building augmented fine-tuning datasets,
launching SeekrFlow fine-tunes, and monitoring fine-tune jobs.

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

Set your API key before running live workflows:

```bash
export SEEKR_API_KEY="..."
```

## Quickstart

Ground-truth augmentation expands reviewed Q/A pairs and merges them with a
base dataset:

```bash
uv run sf-aug-harness \
  --base-input examples/base_sample.jsonl \
  --ground-truth-pairs examples/ground_truth_sample.json \
  --output /tmp/augmented.jsonl \
  --skip-clean
```

Contestations augmentation converts reviewed contestation rows into corrected
ground truth, then runs the same augmentation pipeline. You provide the drafter
agent ID:

```bash
uv run sf-aug-harness \
  --base-input examples/base_sample.jsonl \
  --agent-id agent-XXXXXXXX \
  --contestations examples/contestations_sample.jsonl \
  --output /tmp/augmented.jsonl \
  --skip-clean
```

The bare command opens the Textual TUI:

```bash
uv run sf-aug-harness
```

The CLI is the primary supported interface. The TUI currently provides a simple
guided command builder.

## Commands

- `sf-aug-harness [augment flags]` - run ground-truth or contestations augmentation.
- `sf-aug-harness prepare ...` - clean, dedupe, and rewrite system prompts.
- `sf-aug-harness finetune ...` - submit fine-tuning jobs and write sidecars under `.sf-aug-harness/jobs/`.
- `sf-aug-harness monitor ...` - fetch fine-tuning metrics and render plots.
- `tools/check_agent.py` - verify that a drafter agent is active and has FileSearch.

See `HARNESS.md` for the full CLI reference.

Local runtime state defaults to `.sf-aug-harness/` in the current working
directory. Set `SFAUG_HARNESS_STATE_DIR` to move caches, debug dumps, and
fine-tune job sidecars elsewhere.
