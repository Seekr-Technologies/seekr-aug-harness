from __future__ import annotations

import argparse
import asyncio
import os

from dotenv import load_dotenv
from textual.app import ComposeResult
from textual.containers import Container, Horizontal, Vertical, VerticalScroll
from textual.screen import Screen
from textual.widgets import Button, Checkbox, Collapsible, Footer, Header, Input, Label, Select, Static

from sf_aug_harness.tui.commands import (
    WorkflowPayload,
    append_flag,
    append_option,
    command,
    split_items,
    visible_summary,
)
from sf_aug_harness.tui.screens.dashboard import WorkflowDashboardScreen
from sf_aug_harness.tui.widgets.command_preview import CommandPreview
from sf_aug_harness.tui.widgets.ft_metrics import FineTuneMetricsView
from sf_aug_harness.tui.widgets.path_input import PathInput


class WorkflowFormScreen(Screen[None]):
    """Base class for command-preview workflow forms."""

    BINDINGS = [
        ("escape", "back", "Back"),
    ]

    screen_title = "Workflow"
    screen_subtitle = ""
    note = "Review the collected settings before running the command from your shell."
    show_review_button = True

    def action_back(self) -> None:
        if len(self.app.screen_stack) > 1:
            self.app.pop_screen()

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        with Container(classes="workflow-shell"):
            yield Static(self.screen_title, classes="screen-title")
            if self.screen_subtitle:
                yield Static(self.screen_subtitle, classes="screen-subtitle")
            with VerticalScroll(classes="form-panel"):
                yield from self.compose_form()
                yield Checkbox("Show equivalent command", value=False, id="show-command")
                yield CommandPreview(id="command-preview")
            with Horizontal(classes="button-row"):
                yield Button("Back", id="back")
                if self.show_review_button:
                    yield Button("Review command", id="review-command", variant="primary")
        yield Footer()

    def compose_form(self) -> ComposeResult:
        yield Static("No fields configured.")

    def on_mount(self) -> None:
        self.refresh_command_preview()

    def on_input_changed(self, _: Input.Changed) -> None:
        self.refresh_command_preview()

    def on_select_changed(self, _: Select.Changed) -> None:
        self.refresh_command_preview()

    def on_checkbox_changed(self, _: Checkbox.Changed) -> None:
        self.refresh_command_preview()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "back":
            event.stop()
            self.action_back()
            return
        if event.button.id == "review-command":
            event.stop()
            self.app.push_screen(WorkflowDashboardScreen(self.build_payload()))

    def input_value(self, widget_id: str) -> str:
        return self.query_one(f"#{widget_id}", Input).value.strip()

    def checkbox_value(self, widget_id: str) -> bool:
        return self.query_one(f"#{widget_id}", Checkbox).value

    def select_value(self, widget_id: str) -> str:
        return str(self.query_one(f"#{widget_id}", Select).value)

    def refresh_command_preview(self) -> None:
        preview = self.query_one("#command-preview", CommandPreview)
        preview.set_command(self.build_payload().command)
        preview.display = self.checkbox_value("show-command")

    def build_payload(self) -> WorkflowPayload:
        return WorkflowPayload(
            title=self.screen_title,
            summary=[],
            command="sf-aug-harness",
            note=self.note,
        )


def field(label: str, widget: Input | Select | Checkbox) -> ComposeResult:
    with Vertical(classes="field"):
        yield Label(label, classes="field-label")
        yield widget


class ModeThreeAgentTraceScreen(WorkflowFormScreen):
    screen_title = "Mode 3: agent trace augmentation"
    screen_subtitle = "Run seed questions through an agent and write trace and training outputs."

    def compose_form(self) -> ComposeResult:
        yield from field("Agent ID", Input(placeholder="agent-...", id="agent-id"))
        yield from field("Input JSONL", PathInput(value="seed_questions.jsonl", id="input"))
        with Horizontal(classes="field-grid"):
            yield from field("Limit", Input(value="6000", type="integer", id="limit"))
            yield from field("Model", Input(value="openai/gpt-oss-120b", id="model"))
        with Horizontal(classes="field-grid"):
            yield from field(
                "Search mode",
                Select(
                    [("Both", "both"), ("File search", "file"), ("Web search", "web")],
                    value="both",
                    allow_blank=False,
                    id="search-mode",
                ),
            )
            yield from field("Concurrency", Input(value="5", type="integer", id="concurrency"))
        yield from field("Agent trace output", PathInput(value="agent_data.jsonl", id="agent-output"))
        yield from field("Training output", PathInput(value="cot_data.jsonl", id="cot-output"))
        with Collapsible(title="Advanced settings", collapsed=True):
            with Horizontal(classes="field-grid"):
                yield from field("Sample size", Input(value="0", type="integer", id="sample"))
                yield from field("Sample seed", Input(value="42", type="integer", id="sample-seed"))
            with Horizontal(classes="field-grid"):
                yield from field("Inference timeout", Input(value="180.0", id="inference-timeout"))
                yield from field("Inference retries", Input(value="3", type="integer", id="inference-retries"))
            with Horizontal(classes="checkbox-grid"):
                yield Checkbox("Use async processing", id="async-mode")
                yield Checkbox("Write CGFT format", id="cgft-format")
                yield Checkbox("Disable optimized prompts", id="no-optim-prompts")
                yield Checkbox("Write debug spans", id="debug")

    def build_payload(self) -> WorkflowPayload:
        values = {
            "agent_id": self.input_value("agent-id"),
            "input": self.input_value("input"),
            "limit": self.input_value("limit"),
            "model": self.input_value("model"),
            "search_mode": self.select_value("search-mode"),
            "concurrency": self.input_value("concurrency"),
            "agent_output": self.input_value("agent-output"),
            "cot_output": self.input_value("cot-output"),
            "sample": self.input_value("sample"),
            "sample_seed": self.input_value("sample-seed"),
            "inference_timeout": self.input_value("inference-timeout"),
            "inference_retries": self.input_value("inference-retries"),
            "async_mode": self.checkbox_value("async-mode"),
            "cgft_format": self.checkbox_value("cgft-format"),
            "no_optim_prompts": self.checkbox_value("no-optim-prompts"),
            "debug": self.checkbox_value("debug"),
        }
        parts = ["sf-aug-harness"]
        append_option(parts, "--agent-id", values["agent_id"])
        append_option(parts, "--input", values["input"])
        append_option(parts, "--limit", values["limit"])
        append_option(parts, "--model", values["model"])
        append_option(parts, "--search-mode", values["search_mode"])
        append_option(parts, "--agent-output", values["agent_output"])
        append_option(parts, "--cot-output", values["cot_output"])
        append_option(parts, "--inference-timeout", values["inference_timeout"])
        append_option(parts, "--inference-retries", values["inference_retries"])
        append_option(parts, "--sample", values["sample"])
        append_option(parts, "--sample-seed", values["sample_seed"])
        append_flag(parts, "--async", bool(values["async_mode"]))
        append_option(parts, "--concurrency", values["concurrency"])
        append_flag(parts, "--cgft-format", bool(values["cgft_format"]))
        append_flag(parts, "--no-optim-prompts", bool(values["no_optim_prompts"]))
        append_flag(parts, "--debug", bool(values["debug"]))
        return WorkflowPayload(
            title=self.screen_title,
            command=command(parts),
            note="This screen prepares the agent trace augmentation command.",
            summary=visible_summary(
                [
                    ("Agent ID", values["agent_id"]),
                    ("Input JSONL", values["input"]),
                    ("Limit", values["limit"]),
                    ("Model", values["model"]),
                    ("Search mode", values["search_mode"]),
                    ("Agent trace output", values["agent_output"]),
                    ("Training output", values["cot_output"]),
                    ("Inference timeout", values["inference_timeout"]),
                    ("Inference retries", values["inference_retries"]),
                    ("Sample size", values["sample"]),
                    ("Sample seed", values["sample_seed"]),
                    ("Async processing", values["async_mode"]),
                    ("Concurrency", values["concurrency"]),
                    ("CGFT format", values["cgft_format"]),
                    ("Optimized prompts disabled", values["no_optim_prompts"]),
                    ("Debug spans", values["debug"]),
                ]
            ),
        )


class ModeOneGroundTruthPairsScreen(WorkflowFormScreen):
    screen_title = "Augment using ground truth"
    screen_subtitle = "Merge a reviewed ground-truth seed into a cleaned and paraphrased dataset."

    def compose_form(self) -> ComposeResult:
        yield from field("Base dataset JSONL", PathInput(placeholder="raw_qa_pairs.jsonl", id="base-input"))
        yield from field("Ground-truth seed file", PathInput(placeholder="ground_truth_set.json", id="ground-truth-pairs"))
        yield from field("Output JSONL", PathInput(value="augmented_dataset.jsonl", id="output"))
        with Collapsible(title="Advanced settings", collapsed=True):
            yield from field("Paraphrase model", Input(value="openai/gpt-oss-120b", id="paraphrase-model"))
            yield from field("System prompt override", Input(placeholder="Optional", id="system-prompt"))
            with Horizontal(classes="field-grid"):
                yield from field("In-domain density", Input(value="100", type="integer", id="in-domain-density"))
                yield from field("Adjacent density", Input(value="100", type="integer", id="adjacent-density"))
            with Horizontal(classes="field-grid"):
                yield from field("OOS density", Input(value="40", type="integer", id="oos-density"))
                yield from field("Fresh OOS", Input(value="200", type="integer", id="fresh-oos"))
            yield Checkbox("Skip clean and dedupe", id="skip-clean")

    def build_payload(self) -> WorkflowPayload:
        values = {
            "base_input": self.input_value("base-input"),
            "ground_truth_pairs": self.input_value("ground-truth-pairs"),
            "output": self.input_value("output"),
            "paraphrase_model": self.input_value("paraphrase-model"),
            "system_prompt": self.input_value("system-prompt"),
            "in_domain_density": self.input_value("in-domain-density"),
            "adjacent_density": self.input_value("adjacent-density"),
            "oos_density": self.input_value("oos-density"),
            "fresh_oos": self.input_value("fresh-oos"),
            "skip_clean": self.checkbox_value("skip-clean"),
        }
        parts = ["sf-aug-harness"]
        append_option(parts, "--base-input", values["base_input"])
        append_option(parts, "--ground-truth-pairs", values["ground_truth_pairs"])
        append_option(parts, "--output", values["output"])
        append_option(parts, "--paraphrase-model", values["paraphrase_model"])
        append_option(parts, "--system-prompt", values["system_prompt"])
        append_option(parts, "--in-domain-density", values["in_domain_density"])
        append_option(parts, "--adjacent-density", values["adjacent_density"])
        append_option(parts, "--oos-density", values["oos_density"])
        append_option(parts, "--fresh-oos", values["fresh_oos"])
        append_flag(parts, "--skip-clean", bool(values["skip_clean"]))
        return WorkflowPayload(
            title=self.screen_title,
            command=command(parts),
            note="This screen prepares the ground-truth pairs augmentation command.",
            summary=visible_summary(
                [
                    ("Base dataset JSONL", values["base_input"]),
                    ("Ground-truth seed file", values["ground_truth_pairs"]),
                    ("Output JSONL", values["output"]),
                    ("Paraphrase model", values["paraphrase_model"]),
                    ("System prompt override", values["system_prompt"] or "Auto-generated"),
                    ("In-domain density", values["in_domain_density"]),
                    ("Adjacent density", values["adjacent_density"]),
                    ("OOS density", values["oos_density"]),
                    ("Fresh OOS", values["fresh_oos"]),
                    ("Skip clean and dedupe", values["skip_clean"]),
                ]
            ),
        )


class ContestationsScreen(WorkflowFormScreen):
    screen_title = "Augment using contestations"
    screen_subtitle = "Convert reviewed contestations into corrected ground truth, then augment the dataset."

    def compose_form(self) -> ComposeResult:
        yield from field("Base dataset JSONL", PathInput(placeholder="raw_qa_pairs.jsonl", id="base-input"))
        yield from field("Contestations JSONL", PathInput(placeholder="contestations.jsonl", id="contestations"))
        yield from field("Drafter agent ID", Input(placeholder="agent-...", id="agent-id"))
        with Horizontal(classes="button-row"):
            yield Button("Check drafter agent", id="check-agent")
        yield Static("", id="agent-check-status", classes="status-note")
        yield from field("Output JSONL", PathInput(value="augmented_dataset.jsonl", id="output"))
        with Collapsible(title="Advanced settings", collapsed=True):
            yield from field("Paraphrase model", Input(value="openai/gpt-oss-120b", id="paraphrase-model"))
            yield from field("Judge model", Input(value="Qwen/Qwen2.5-72B-Instruct", id="judge-model"))
            yield from field("System prompt override", Input(placeholder="Optional", id="system-prompt"))
            with Horizontal(classes="field-grid"):
                yield from field("In-domain density", Input(value="100", type="integer", id="in-domain-density"))
                yield from field("Adjacent density", Input(value="100", type="integer", id="adjacent-density"))
            with Horizontal(classes="field-grid"):
                yield from field("OOS density", Input(value="40", type="integer", id="oos-density"))
                yield from field("Fresh OOS", Input(value="200", type="integer", id="fresh-oos"))
            with Horizontal(classes="field-grid"):
                yield from field("Judge top K", Input(placeholder="Auto", type="integer", id="judge-top-k"))
                yield from field("Draft candidates", Input(value="3", type="integer", id="draft-candidates"))
            with Horizontal(classes="field-grid"):
                yield from field("Max revisions", Input(value="5", type="integer", id="max-revisions"))
                yield from field("Judge retries", Input(value="5", type="integer", id="judge-retries"))
            with Horizontal(classes="field-grid"):
                yield from field("Judge deploy timeout", Input(value="600", type="integer", id="judge-deploy-timeout"))
                yield from field("Concurrency", Input(value="5", type="integer", id="concurrency"))
            yield from field(
                "Judge reasoning effort",
                Select(
                    [
                        ("Performance optimized", "performance_optimized"),
                        ("Speed optimized", "speed_optimized"),
                        ("Low", "low"),
                        ("Medium", "medium"),
                        ("High", "high"),
                    ],
                    value="performance_optimized",
                    allow_blank=False,
                    id="judge-reasoning-effort",
                ),
            )
            with Horizontal(classes="checkbox-grid"):
                yield Checkbox("Skip clean and dedupe", id="skip-clean")
                yield Checkbox("Use async processing", id="async-mode")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "check-agent":
            self.check_agent()
            return
        super().on_button_pressed(event)

    def check_agent(self) -> None:
        status = self.query_one("#agent-check-status", Static)
        agent_id = self.input_value("agent-id")
        if not agent_id:
            status.update("Enter a drafter agent ID first.")
            return
        load_dotenv()
        api_key = os.environ.get("SEEKR_API_KEY")
        if not api_key:
            status.update("SEEKR_API_KEY is not set. Add it to .env or the shell, then retry.")
            return
        status.update("Checking drafter agent...")
        try:
            from seekrai import SeekrFlow

            from sf_aug_harness.engine.contestations import validate_drafter_agent

            config = validate_drafter_agent(SeekrFlow(api_key=api_key), agent_id)
        except Exception as exc:
            status.update(f"Agent check failed: {type(exc).__name__}: {exc}")
            return
        status.update(
            "FileSearch verified: "
            f"index={config.file_search_index}, top_k={config.drafter_top_k}, "
            f"score_threshold={config.score_threshold}"
        )

    def build_payload(self) -> WorkflowPayload:
        values = {
            "base_input": self.input_value("base-input"),
            "contestations": self.input_value("contestations"),
            "agent_id": self.input_value("agent-id"),
            "output": self.input_value("output"),
            "paraphrase_model": self.input_value("paraphrase-model"),
            "judge_model": self.input_value("judge-model"),
            "system_prompt": self.input_value("system-prompt"),
            "in_domain_density": self.input_value("in-domain-density"),
            "adjacent_density": self.input_value("adjacent-density"),
            "oos_density": self.input_value("oos-density"),
            "fresh_oos": self.input_value("fresh-oos"),
            "judge_top_k": self.input_value("judge-top-k"),
            "draft_candidates": self.input_value("draft-candidates"),
            "max_revisions": self.input_value("max-revisions"),
            "judge_retries": self.input_value("judge-retries"),
            "judge_deploy_timeout": self.input_value("judge-deploy-timeout"),
            "concurrency": self.input_value("concurrency"),
            "judge_reasoning_effort": self.select_value("judge-reasoning-effort"),
            "skip_clean": self.checkbox_value("skip-clean"),
            "async_mode": self.checkbox_value("async-mode"),
        }
        parts = ["sf-aug-harness"]
        append_option(parts, "--base-input", values["base_input"])
        append_option(parts, "--contestations", values["contestations"])
        append_option(parts, "--agent-id", values["agent_id"])
        append_option(parts, "--output", values["output"])
        append_option(parts, "--paraphrase-model", values["paraphrase_model"])
        append_option(parts, "--judge-model", values["judge_model"])
        append_option(parts, "--system-prompt", values["system_prompt"])
        append_option(parts, "--in-domain-density", values["in_domain_density"])
        append_option(parts, "--adjacent-density", values["adjacent_density"])
        append_option(parts, "--oos-density", values["oos_density"])
        append_option(parts, "--fresh-oos", values["fresh_oos"])
        append_option(parts, "--judge-top-k", values["judge_top_k"])
        append_option(parts, "--draft-candidates", values["draft_candidates"])
        append_option(parts, "--max-revisions", values["max_revisions"])
        append_option(parts, "--judge-retries", values["judge_retries"])
        append_option(parts, "--judge-deploy-timeout", values["judge_deploy_timeout"])
        append_option(parts, "--judge-reasoning-effort", values["judge_reasoning_effort"])
        append_flag(parts, "--skip-clean", bool(values["skip_clean"]))
        append_flag(parts, "--async", bool(values["async_mode"]))
        append_option(parts, "--concurrency", values["concurrency"])
        return WorkflowPayload(
            title=self.screen_title,
            command=command(parts),
            note="This screen prepares the contestations augmentation command.",
            summary=visible_summary(
                [
                    ("Base dataset JSONL", values["base_input"]),
                    ("Contestations JSONL", values["contestations"]),
                    ("Drafter agent ID", values["agent_id"]),
                    ("Output JSONL", values["output"]),
                    ("Paraphrase model", values["paraphrase_model"]),
                    ("Judge model", values["judge_model"]),
                    ("System prompt override", values["system_prompt"] or "Auto-generated"),
                    ("In-domain density", values["in_domain_density"]),
                    ("Adjacent density", values["adjacent_density"]),
                    ("OOS density", values["oos_density"]),
                    ("Fresh OOS", values["fresh_oos"]),
                    ("Judge top K", values["judge_top_k"] or "Auto"),
                    ("Draft candidates", values["draft_candidates"]),
                    ("Max revisions", values["max_revisions"]),
                    ("Judge retries", values["judge_retries"]),
                    ("Judge deploy timeout", values["judge_deploy_timeout"]),
                    ("Judge reasoning effort", values["judge_reasoning_effort"]),
                    ("Skip clean and dedupe", values["skip_clean"]),
                    ("Async processing", values["async_mode"]),
                    ("Concurrency", values["concurrency"]),
                ]
            ),
        )


class FineTuneLaunchScreen(WorkflowFormScreen):
    screen_title = "Launch fine-tune"
    screen_subtitle = "Prepare one or more fine-tuning jobs from training files, dataset IDs, or filenames."

    def compose_form(self) -> ComposeResult:
        yield from field("Training file(s)", PathInput(placeholder="augmented.jsonl, file-id", id="datasets"))
        with Horizontal(classes="field-grid"):
            yield from field("Project", Input(value="NIST ", id="project"))
            yield from field("Base model", Input(value="meta-llama/Llama-3.1-8B-Instruct", id="base-model"))
        with Horizontal(classes="field-grid"):
            yield from field(
                "Fine-tuning mode",
                Select([("LoRA", "lora"), ("Full", "full")], value="lora", allow_blank=False, id="fine-tuning-mode"),
            )
            yield from field("Experiment name", Input(placeholder="Optional", id="experiment-name"))
        with Collapsible(title="Training settings", collapsed=False):
            with Horizontal(classes="field-grid"):
                yield from field("Batch size", Input(value="1", type="integer", id="batch-size"))
                yield from field("Epochs", Input(value="5", type="integer", id="n-epochs"))
            with Horizontal(classes="field-grid"):
                yield from field("Checkpoints", Input(value="1", type="integer", id="n-checkpoints"))
                yield from field("Learning rate", Input(value="2e-5", id="learning-rate"))
            with Horizontal(classes="field-grid"):
                yield from field("Max length", Input(value="128000", type="integer", id="max-length"))
                yield from field("Validation dataset", PathInput(placeholder="Optional", id="validation-dataset"))
            with Horizontal(classes="checkbox-grid"):
                yield Checkbox("Gradient checkpointing", value=True, id="gradient-checkpointing")
                yield Checkbox("Split local dataset", id="split-dataset")
        with Collapsible(title="Infrastructure and LoRA", collapsed=True):
            with Horizontal(classes="field-grid"):
                yield from field("Accelerators", Input(value="1", type="integer", id="n-accelerators"))
                yield from field("Accelerator type", Input(value="MI300X", id="accel-type"))
            with Horizontal(classes="field-grid"):
                yield from field("Train ratio", Input(value="0.9", id="train-ratio"))
                yield from field("Split seed", Input(value="13", type="integer", id="split-seed"))
            with Horizontal(classes="field-grid"):
                yield from field("LoRA rank", Input(value="128", type="integer", id="lora-r"))
                yield from field("LoRA alpha", Input(value="128", type="integer", id="lora-alpha"))

    def build_payload(self) -> WorkflowPayload:
        values = {
            "datasets": self.input_value("datasets"),
            "project": self.input_value("project"),
            "base_model": self.input_value("base-model"),
            "fine_tuning_mode": self.select_value("fine-tuning-mode"),
            "experiment_name": self.input_value("experiment-name"),
            "batch_size": self.input_value("batch-size"),
            "n_epochs": self.input_value("n-epochs"),
            "n_checkpoints": self.input_value("n-checkpoints"),
            "learning_rate": self.input_value("learning-rate"),
            "max_length": self.input_value("max-length"),
            "validation_dataset": self.input_value("validation-dataset"),
            "gradient_checkpointing": self.checkbox_value("gradient-checkpointing"),
            "split_dataset": self.checkbox_value("split-dataset"),
            "n_accelerators": self.input_value("n-accelerators"),
            "accel_type": self.input_value("accel-type"),
            "train_ratio": self.input_value("train-ratio"),
            "split_seed": self.input_value("split-seed"),
            "lora_r": self.input_value("lora-r"),
            "lora_alpha": self.input_value("lora-alpha"),
        }
        parts = ["sf-aug-harness", "finetune"]
        datasets = split_items(values["datasets"])
        for dataset in datasets:
            parts.extend(["--training-file", dataset])
        append_option(parts, "--project", values["project"])
        append_option(parts, "--base-model", values["base_model"])
        append_option(parts, "--fine-tuning-mode", values["fine_tuning_mode"])
        append_option(parts, "--experiment-name", values["experiment_name"])
        append_option(parts, "--batch-size", values["batch_size"])
        append_option(parts, "--n-epochs", values["n_epochs"])
        append_option(parts, "--n-checkpoints", values["n_checkpoints"])
        append_option(parts, "--learning-rate", values["learning_rate"])
        append_option(parts, "--max-length", values["max_length"])
        append_option(parts, "--validation-dataset", values["validation_dataset"])
        append_flag(parts, "--gradient-checkpointing", bool(values["gradient_checkpointing"]))
        if not values["gradient_checkpointing"]:
            parts.append("--no-gradient-checkpointing")
        append_flag(parts, "--split-dataset", bool(values["split_dataset"]))
        append_option(parts, "--n-accelerators", values["n_accelerators"])
        append_option(parts, "--accel-type", values["accel_type"])
        append_option(parts, "--train-ratio", values["train_ratio"])
        append_option(parts, "--split-seed", values["split_seed"])
        append_option(parts, "--lora-r", values["lora_r"])
        append_option(parts, "--lora-alpha", values["lora_alpha"])
        return WorkflowPayload(
            title=self.screen_title,
            command=command(parts),
            note="This screen prepares the fine-tune launch command.",
            summary=visible_summary(
                [
                    ("Training file(s)", ", ".join(datasets)),
                    ("Project", values["project"]),
                    ("Base model", values["base_model"]),
                    ("Fine-tuning mode", values["fine_tuning_mode"]),
                    ("Experiment name", values["experiment_name"] or "Generated"),
                    ("Batch size", values["batch_size"]),
                    ("Epochs", values["n_epochs"]),
                    ("Checkpoints", values["n_checkpoints"]),
                    ("Learning rate", values["learning_rate"]),
                    ("Max length", values["max_length"]),
                    ("Validation dataset", values["validation_dataset"]),
                    ("Gradient checkpointing", values["gradient_checkpointing"]),
                    ("Split local dataset", values["split_dataset"]),
                    ("Accelerators", values["n_accelerators"]),
                    ("Accelerator type", values["accel_type"]),
                    ("Train ratio", values["train_ratio"]),
                    ("Split seed", values["split_seed"]),
                    ("LoRA rank", values["lora_r"]),
                    ("LoRA alpha", values["lora_alpha"]),
                ]
            ),
        )


class FineTuneMonitorScreen(WorkflowFormScreen):
    screen_title = "Monitor fine-tune"
    screen_subtitle = "Fetch fine-tune status and render live loss and accuracy metrics."
    show_review_button = False

    def __init__(self) -> None:
        super().__init__()
        self._monitoring = False

    def compose_form(self) -> ComposeResult:
        yield from field("Fine-tune job ID(s)", Input(placeholder="ft-..., ft-...", id="ft-ids"))
        yield from field("Refresh seconds", Input(value="30", type="integer", id="refresh-seconds"))
        yield Static(
            "Leave blank to use saved job IDs or SEEKR_FINE_TUNE_ID.",
            classes="field-help",
        )
        with Horizontal(classes="button-row"):
            yield Button("Start monitoring", id="monitor-now", variant="primary")
            yield Button("Stop", id="stop-monitor")
        yield Static("", id="monitor-status", classes="status-note")
        yield FineTuneMetricsView(id="fine-tune-metrics")

    def action_back(self) -> None:
        self._monitoring = False
        super().action_back()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "monitor-now":
            event.stop()
            self.start_monitor()
            return
        if event.button.id == "stop-monitor":
            event.stop()
            self.stop_monitor()
            return
        super().on_button_pressed(event)

    def start_monitor(self) -> None:
        status = self.query_one("#monitor-status", Static)
        if self._monitoring:
            status.update("Already monitoring.")
            return
        self._monitoring = True
        status.update("Fetching fine-tune metrics...")
        self.run_worker(self.monitor_loop(), exclusive=True, exit_on_error=False)

    def stop_monitor(self) -> None:
        self._monitoring = False
        self.query_one("#monitor-status", Static).update("Monitoring stopped.")

    async def monitor_loop(self) -> None:
        terminal = {"completed", "failed", "cancelled", "canceled"}
        try:
            while self._monitoring:
                current_status = await self.monitor_once()
                if current_status and current_status.lower() in terminal:
                    self._monitoring = False
                    return
                await asyncio.sleep(self.refresh_seconds())
        finally:
            self._monitoring = False

    def refresh_seconds(self) -> float:
        try:
            return max(5.0, float(self.input_value("refresh-seconds")))
        except ValueError:
            return 30.0

    async def monitor_once(self) -> str | None:
        status = self.query_one("#monitor-status", Static)
        metrics_view = self.query_one("#fine-tune-metrics", FineTuneMetricsView)
        load_dotenv()
        api_key = os.environ.get("SEEKR_API_KEY")
        if not api_key:
            status.update("SEEKR_API_KEY is not set. Add it to .env or the shell, then retry.")
            return None

        try:
            from seekrai import SeekrFlow

            from sf_aug_harness.engine.monitor import get_job_metrics, resolve_ft_ids

            ft_ids = split_items(self.input_value("ft-ids"))
            if not ft_ids:
                args = argparse.Namespace(ft_ids=[], sidecar_dir=None)
                ft_ids = await asyncio.to_thread(resolve_ft_ids, args)
            if not ft_ids:
                status.update("No fine-tune ID found.")
                return None

            client = SeekrFlow(api_key=api_key)
            metrics = await asyncio.to_thread(get_job_metrics, ft_ids[0], client)
        except Exception as exc:
            status.update(f"Monitor failed: {type(exc).__name__}: {exc}")
            return None

        metrics_view.update_from_job_status(
            metrics.job_status,
            loss_points=metrics.loss_points,
            validation_loss_points=metrics.validation_loss_points,
            accuracy_points=metrics.accuracy_points,
        )
        if len(ft_ids) > 1:
            status.update(f"Showing {ft_ids[0]}. Multiple-job TUI monitoring is not wired yet.")
        else:
            status.update(f"Updated {ft_ids[0]}: {metrics.job_status.status}.")
        return metrics.job_status.status

    def build_payload(self) -> WorkflowPayload:
        ft_ids = split_items(self.input_value("ft-ids"))
        parts = ["sf-aug-harness", "monitor"]
        for ft_id in ft_ids:
            parts.extend(["--ft-id", ft_id])
        return WorkflowPayload(
            title=self.screen_title,
            command=command(parts),
            note="This screen prepares the fine-tune monitor command.",
            summary=visible_summary(
                [
                    ("Fine-tune job ID(s)", ", ".join(ft_ids) or "Saved file or environment variable"),
                    ("Output", "Loss and accuracy plots"),
                ]
            ),
        )
