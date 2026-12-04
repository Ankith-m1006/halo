"""Train Halo offline GRPO from scored TRAIN completions and a warm-start adapter."""

import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import torch
from datasets import Dataset

from halo.checkpoint.parallel.adapters import restore_adapters
from halo.configs.grpo_offline import OfflineGRPOConfig, OfflineGRPOScriptArguments
from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.script_arguments import ModelArguments
from halo.data.conversation import template_column_kwargs
from halo.entrypoints.model_setup import (
    apply_prompt_completion_window,
    default_padded_attn_implementation,
    load_export_processor,
    load_model_and_tokenizer,
    log_model_info,
)
from halo.entrypoints.script import (
    configure_balancing_and_build_callbacks,
    distributed_trainer_kwargs,
    init_training_script,
    parse_script_args,
    run_trainer,
    with_distributed_teardown,
)
from halo.model_loading.parallel.peft_setup import configure_adapter_training
from halo.runtime.ranks import get_global_world_size
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from scripts.training.grpo.offline import render_offline_grpo_row

METRIC_COLUMNS = ("total", "label", "evidence", "invalid")
METRIC_NAMES = ("reward_mean", "label_mean", "evidence_mean", "invalid_rate")


@dataclass
class ReceiptsScriptArguments(OfflineGRPOScriptArguments):
    initial_adapter: str = ""


def load_groups(source):
    """Load and validate one finite, pre-scored training group per JSONL row."""
    path = Path(source).resolve()
    if not path.is_relative_to(Path("/receipts-data").resolve()) or path.suffix != ".jsonl":
        raise ValueError("The training groups must be a JSONL file under /receipts-data")
    groups = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not groups:
        raise ValueError("No offline GRPO groups")
    for index, row in enumerate(groups):
        completions, rewards, parts = row["completions"], row["rewards"], row["parts"]
        if len(completions) < 2 or not len(completions) == len(rewards) == len(parts):
            raise ValueError(f"Group {index}: mismatched completions, rewards or reward parts")
        for reward, part in zip(rewards, parts, strict=True):
            values = [float(part[name]) for name in METRIC_COLUMNS]
            if not all(math.isfinite(value) for value in values) or not math.isclose(reward, values[0]):
                raise ValueError(f"Group {index}: invalid or mismatched reward")
            if values[-1] not in (0.0, 1.0):
                raise ValueError(f"Group {index}: invalid rate input is not binary")
    return groups


class RewardCollator:
    """Carry reward components to the consuming training step, outside Halo's loss."""

    def __init__(self, collator):
        self.collator = collator

    def __call__(self, features):
        batch = self.collator(features)
        batch["receipt_reward_parts"] = torch.tensor(
            [feature["receipt_reward_parts"] for feature in features], dtype=torch.float32
        )
        return batch


class ReceiptsOfflineTrainer(OfflineGRPOTrainer):
    """Log sampled-data reward diagnostics alongside the official offline objective."""

    def attach_reward_parts(self, groups):
        # Halo preserves input group and completion order at tokenization, except
        # for fully degenerate groups it explicitly drops.
        indices = self.train_dataset["group_id"]
        expected = {
            idx: len(row["parts"])
            for idx, row in enumerate(groups)
            if not self.args.drop_degenerate_groups or min(row["rewards"]) != max(row["rewards"])
        }
        if dict(Counter(indices)) != expected:
            raise ValueError("Tokenized rows do not match the scored completion groups")
        offsets = Counter()
        metric_rows = []
        for idx in indices:
            part = groups[idx]["parts"][offsets[idx]]
            offsets[idx] += 1
            metric_rows.append([float(part[name]) for name in METRIC_COLUMNS])
        self.train_dataset = self.train_dataset.add_column("receipt_reward_parts", metric_rows)
        self.data_collator = RewardCollator(self.data_collator)
        self.reward_buffer = []
        self.positive_buffer = []

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        parts = inputs.pop("receipt_reward_parts")
        positive = inputs["advantage"].detach() >= 0
        loss = super().compute_loss(model, inputs, return_outputs, num_items_in_batch)
        if model.training:
            self.reward_buffer.append(parts.detach())
            self.positive_buffer.append(positive)
        return loss

    def log(self, logs, start_time=None):
        if getattr(self, "reward_buffer", None):
            parts = torch.cat(self.reward_buffer)
            positive = torch.cat(self.positive_buffer)
            logs = {
                **logs,
                **dict(zip(METRIC_NAMES, parts.mean(dim=0).tolist(), strict=True)),
                "reward_samples": parts.size(0),
                "kl_positive_samples": int(positive.sum().item()),
                "kl_negative_samples": int((~positive).sum().item()),
            }
            self.reward_buffer.clear()
            self.positive_buffer.clear()
        super().log(logs, start_time)


def main():
    args, config, model_config, dist_args = parse_script_args(
        ReceiptsScriptArguments, OfflineGRPOConfig, ModelArguments, ParallelismArguments
    )
    if get_global_world_size() != 1:
        raise ValueError("RECEIPTS offline diagnostics support a single GPU")
    if not model_config.use_peft or not args.initial_adapter:
        raise ValueError("A starting LoRA adapter is required")
    if config.resume_from_checkpoint:
        raise ValueError("Warm-start a new optimizer from initial_adapter, not SFT trainer state")
    if config.eval_strategy != "no" or args.generate_eval_examples or args.test_size is not None:
        raise ValueError("The GRPO training job must not load an evaluation split")
    if config.logging_steps != 1:
        raise ValueError("Set logging_steps: 1 for actual per-step reward diagnostics")
    if not isinstance(args.dataset, str) or args.dataset_ratio is not None:
        raise ValueError("Use exactly one pre-scored TRAIN dataset without ratio selection")
    groups = load_groups(args.dataset)
    context = init_training_script(
        args, config, model_config, dist_args, script_prefix="receipts-offline-grpo", trainer_cls=OfflineGRPOTrainer
    )
    if context.resume_checkpoint is not None:
        raise ValueError("Start a new GRPO run rather than resuming another trainer state")
    requested_attn = default_padded_attn_implementation(
        model_config, sinks_reset=args.reset_sinks, context_parallel=False
    )
    model, tokenizer = load_model_and_tokenizer(context, config, model_config, args, attn_default=requested_attn)
    tokenizer, _ = apply_prompt_completion_window(
        args,
        model,
        tokenizer,
        max_prompt_length=config.max_prompt_length,
        max_completion_length=config.max_completion_length,
    )
    peft_config = configure_adapter_training(args, model, model_config, "CAUSAL_LM")
    log_model_info(model, tokenizer)
    rows = [
        render_offline_grpo_row(
            {key: group[key] for key in ("prompt", "completions", "rewards")},
            tokenizer,
            **template_column_kwargs(args),
        )
        for group in groups
    ]
    callbacks = configure_balancing_and_build_callbacks(args, config, model, context)
    trainer = ReceiptsOfflineTrainer(
        model=model,
        args=config,
        train_dataset=Dataset.from_list(rows),
        eval_dataset=None,
        processing_class=tokenizer,
        peft_config=peft_config,
        callbacks=callbacks,
        resume_checkpoint=None,
        **distributed_trainer_kwargs(args, context.parallelism_config, dataset_presharded=False),
    )
    adapter_path = restore_adapters(args.initial_adapter, trainer.model, is_cp_mode=False)
    if adapter_path is None:
        raise ValueError("Required starting adapter was not restored")
    trainer.attach_reward_parts(groups)
    trainer.export_processing_class = load_export_processor(model_config, args, tokenizer)
    run_trainer(trainer, context, method_name="RECEIPTS offline GRPO")


if __name__ == "__main__":
    with_distributed_teardown(main)()
