# SeekrFlow Augmentation Harness CLI Reference

`sf-aug-harness` produces fine-tuning-ready chat datasets for SeekrFlow LoRA
fine-tuning. Customers bring their base training dataset. For contestations
augmentation, customers also bring their own deployed drafter/agent ID.

## Requirements

- Python 3.13+
- `uv`
- `SEEKR_API_KEY` in the environment or `.env`
- A base training dataset in JSONL chat format
- A deployed drafter/agent with FileSearch for contestations augmentation

## Run With uvx

Run the CLI directly from a git repo without cloning first:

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

## Augment Using Ground Truth

Use this when you have reviewed Q/A pairs in GT schema:

```json
{
  "test_id": "in_domain_1",
  "domain": "in-domain",
  "question": "What is the CalFresh gross income limit for a household of 5?",
  "ground_truth": "For this sample, the CalFresh gross income limit for a household of 5 is $1,750 per month.",
  "key_facts": ["$1,750", "household of 5"],
  "grading_notes": "Answer must include the household size and monthly limit."
}
```

Run:

```bash
uv run sf-aug-harness \
  --base-input raw_qa_pairs.jsonl \
  --ground-truth-pairs ground_truth_set.json \
  --output augmented.jsonl
```

Useful flags:

- `--skip-clean` skips base clean and embedding dedupe.
- `--system-prompt "..."` applies an explicit system prompt.
- `--paraphrase-model MODEL` overrides the Stage 2 paraphrase model.
- `--in-domain-density`, `--adjacent-density`, `--oos-density`, and
  `--fresh-oos` control Stage 2 expansion volume. Defaults are production
  oriented; use small values for smoke tests.

## Augment Using Contestations

Use this when you have contestations about bad fine-tuned model answers. The
harness uses your drafter agent, creates a temporary judge agent for the run,
writes a corrected seed file, then runs ground-truth augmentation.

Check a drafter agent before running:

```bash
SEEKR_API_KEY=... uv run python tools/check_agent.py agent-XXXXXXXX
```

Input JSONL rows:

```json
{
  "test_id": "contestation_1",
  "domain": "in-domain",
  "question": "What is the CalFresh gross income limit for a household of 5?",
  "ft_output": "The limit is about $1,116 per month.",
  "contestation": "The amount should be $1,750 per month for this sample."
}
```

Run:

```bash
uv run sf-aug-harness \
  --base-input raw_qa_pairs.jsonl \
  --agent-id agent-XXXXXXXX \
  --contestations contestations.jsonl \
  --output augmented.jsonl
```

Contestations augmentation outputs:

- `augmented.corrected_seed.jsonl`
- `augmented.contestations_report.json`
- `augmented.judge_agent_id.txt` while the judge is running
- `augmented.jsonl`

Recommended pilot workflow: start with 5 to 10 contestation rows to verify your
drafter agent's FileSearch coverage before scaling to the full corpus.

Minimal CLI smoke:

```bash
uv run sf-aug-harness \
  --base-input examples/base_sample.jsonl \
  --agent-id agent-XXXXXXXX \
  --contestations examples/contestations_sample.jsonl \
  --output /tmp/sf-aug-smoke.jsonl \
  --skip-clean \
  --draft-candidates 1 \
  --max-revisions 1 \
  --in-domain-density 1 \
  --adjacent-density 1 \
  --oos-density 1 \
  --fresh-oos 0
```

## Prepare

```bash
uv run sf-aug-harness prepare raw_qa_pairs.jsonl
```

This cleans single-turn chat rows, deduplicates semantically with embeddings,
and rewrites system prompts.

## Fine-Tune

Submit a job and return immediately:

```bash
uv run sf-aug-harness finetune \
  --training-file augmented.jsonl \
  --project-id proj-XXXXXXXX \
  --base-model meta-llama/Llama-3.1-8B-Instruct
```

Each submitted job writes `.sf-aug-harness/jobs/<job_id>.json` with the job id,
command, hyperparameters, model, project, and infrastructure settings. The
latest submitted job list is written to `.sf-aug-harness/jobs/ft_job_ids.json` so
`sf-aug-harness monitor` can find recent jobs without extra flags. Override this
location with `--sidecar-dir`.

Use `--wait` if you want the command to block until terminal status.

## Monitor

```bash
uv run sf-aug-harness monitor --ft-id ft-XXXXXXXX
```

This fetches fine-tuning events and writes loss/accuracy plots under `plots/`.

## Local Runtime State

`sf-aug-harness` keeps tool-owned runtime state under `.sf-aug-harness/` in the
current working directory by default. Set `SFAUG_HARNESS_STATE_DIR` to choose a
different location.

- `.sf-aug-harness/jobs/` stores fine-tune launch sidecars and `ft_job_ids.json`.
- `.sf-aug-harness/cache/` stores resumable internal checkpoints.
- `.sf-aug-harness/debug/` stores debug-only span dumps when `--debug` is used.

Augmentation dataset artifacts stay next to the explicit `--output` path
because they are part of the requested output set.

## TUI

```bash
uv run sf-aug-harness
```

The TUI is a guided command builder for the same CLI workflows.
