import logging
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from trainer_tools.hooks import (
    AMPHook,
    GradientAccumulationHook,
    Loss,
    LRSchedulerHook,
    MetricsHook,
    ProgressBarHook,
)
from trainer_tools.hooks.base import BaseHook
from trainer_tools.trainer import Trainer
from trainer_tools.utils import random_seed

from tdl_project.finetune.config import (
    FinetuneConfig,
    accumulation_steps,
    baseline_lr_multiplier,
    scheduled_sample_count,
    to_omega,
)
from tdl_project.finetune.data import JsonlChatDataset, RepeatDataset, collate, encode_messages
from tdl_project.finetune.loss import causal_lm_loss
from tdl_project.finetune.model import freeze_lora_a, load_model, load_tokenizer
from tdl_project.finetune.ntk import EmpiricalNtkHook, random_probe_messages, read_styles
from tdl_project.utils.hooks import LoraCheckpointHook

log = logging.getLogger(__name__)


class KeepQuantizedPlacementHook(BaseHook):
    """Trainer.fit always calls model.to. 4-bit and device_map weights reject that move."""

    ord = -1000

    def before_fit(self, trainer: Trainer) -> None:
        model = trainer.model
        if not _placement_is_fixed(model):
            return
        model.to = lambda *args, **kwargs: model


def _placement_is_fixed(model: nn.Module) -> bool:
    base = getattr(model, "base_model", None)
    candidates = [model, base, getattr(base, "model", None) if base is not None else None]
    for candidate in candidates:
        if candidate is None:
            continue
        if getattr(candidate, "is_loaded_in_4bit", False) or getattr(candidate, "is_loaded_in_8bit", False):
            return True
        device_map = getattr(candidate, "hf_device_map", None)
        if device_map:
            return True
    return False


def _forward_loss(
    model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    labels: torch.Tensor,
) -> torch.Tensor:
    logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
    return causal_lm_loss(logits, labels)


_COMPILED_FORWARD_LOSS = torch.compile(_forward_loss)


def train_step(batch: dict[str, torch.Tensor], trainer: Trainer) -> dict[str, torch.Tensor]:
    step = _COMPILED_FORWARD_LOSS if bool(trainer.config.compile) else _forward_loss
    loss = step(trainer.model, batch["input_ids"], batch["attention_mask"], batch["labels"])
    # GradientAccumulationHook divides result["loss"] before backward. token_loss stays the mean NLL.
    return {"loss": loss, "token_loss": loss.detach()}


def build_hooks(config: FinetuneConfig) -> list[BaseHook]:
    output_dir = Path(config.output_dir)
    hooks: list[BaseHook] = [KeepQuantizedPlacementHook()]
    if str(config.device).startswith("cuda"):
        hooks.append(AMPHook(dtype=torch.bfloat16, device_type="cuda"))
    hooks.extend(
        [
            GradientAccumulationHook(steps=accumulation_steps(config)),
            LRSchedulerHook(
                lambda opt: torch.optim.lr_scheduler.LambdaLR(
                    opt,
                    lambda step: baseline_lr_multiplier(step, config.warmup_steps, config.max_steps),
                )
            ),
            MetricsHook(
                metrics=[Loss(loss_key="token_loss")],
                tracker_type="trackio",
                project="tdl-project",
                name=output_dir.name,
                config=to_omega(config),
                resume="allow" if config.resume_path else "never",
                freq=1,
            ),
            ProgressBarHook(),
            LoraCheckpointHook(
                save_dir=str(output_dir),
                save_every_steps=config.save_every,
                keep_last=2,
                resume_path=config.resume_path or None,
            ),
        ]
    )
    return hooks


def build_trainer(model: nn.Module, train_dl: DataLoader, config: FinetuneConfig) -> Trainer:
    trainable = freeze_lora_a(model)
    optimizer = torch.optim.AdamW(trainable, lr=config.learning_rate, weight_decay=config.weight_decay)
    return Trainer(
        model=model,
        train_step=train_step,
        train_dl=train_dl,
        valid_dl=None,
        optim=optimizer,
        epochs=1,
        hooks=build_hooks(config),
        device=config.device,
        config=to_omega(config),
    )


def run(config: FinetuneConfig) -> None:
    if not config.data_path:
        raise ValueError("data_path is required")
    path = Path(config.data_path)
    if not path.is_file():
        raise FileNotFoundError(path)

    random_seed(config.seed)
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = load_tokenizer(config.model_name)
    model = load_model(config)
    if getattr(model.config, "pad_token_id", None) is None:
        model.config.pad_token_id = tokenizer.pad_token_id

    dataset = JsonlChatDataset(path, tokenizer, config.max_length, config.enable_thinking)
    repeated = RepeatDataset(dataset, scheduled_sample_count(config))
    loader = DataLoader(
        repeated,
        batch_size=config.micro_batch_size,
        shuffle=False,
        collate_fn=lambda batch: collate(batch, tokenizer.pad_token_id, config.max_length),
        pin_memory=str(config.device).startswith("cuda"),
    )
    trainer = build_trainer(model, loader, config)
    if config.ntk:
        styles = read_styles(path)
        if len(styles) != len(dataset):
            raise ValueError(f"style rows {len(styles)} do not match {len(dataset)} encoded examples")
        probe_examples = None
        if config.ntk_probes == "random":
            probe_examples = [
                (style, encode_messages(tokenizer, messages, config.max_length, config.enable_thinking))
                for style, messages in random_probe_messages()
            ]
        trainer.hooks.append(
            EmpiricalNtkHook(
                dataset,
                styles,
                tokenizer.pad_token_id,
                k=config.ntk_k,
                every=config.ntk_every,
                window=10 * config.effective_batch_size,
                max_steps=config.max_steps,
                probe_examples=probe_examples,
            )
        )
        log.info(
            "eNTK ablation k=%d every=%d probes=%s window=%d",
            config.ntk_k,
            config.ntk_every,
            config.ntk_probes,
            10 * config.effective_batch_size,
        )
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    log.info(
        "examples=%d micro_batches=%d grad_accum=%d optimizer_steps=%d trainable=%d",
        len(dataset),
        len(loader),
        accumulation_steps(config),
        config.max_steps,
        trainable,
    )
    trainer.fit()

    adapter_dir = output_dir / "adapter"
    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    log.info("saved adapter to %s", adapter_dir)
