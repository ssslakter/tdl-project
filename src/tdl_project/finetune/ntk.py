"""eNTK ablation for LoRA-FA, following Schulz, Mack, and Lin (2026)."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import torch
from torch import nn
from trainer_tools.hooks.base import BaseHook
from trainer_tools.trainer import Trainer

from tdl_project.finetune.data import JsonlChatDataset, collate
from tdl_project.finetune.loss import causal_lm_loss

log = logging.getLogger(__name__)

PROBE_COUNT = 4


def read_styles(path: Path) -> list[str]:
    styles: list[str] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            style = row.get("style") if isinstance(row, dict) else None
            if style not in ("en", "ru"):
                raise ValueError(f"{path}:{line_number} needs style en or ru for eNTK ablation")
            styles.append(str(style))
    return styles


def _forward_loss(
    model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    labels: torch.Tensor,
) -> torch.Tensor:
    logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
    return causal_lm_loss(logits, labels)


class EmpiricalNtkHook(BaseHook):
    """Remove the LoRA-B displacement along Russian-favoring eNTK directions."""

    ord = -4

    def __init__(
        self,
        dataset: JsonlChatDataset,
        styles: list[str],
        pad_id: int,
        k: int,
        every: int,
        window: int,
        max_steps: int,
        probe_examples: list[tuple[str, dict[str, list[int]]]] | None = None,
    ) -> None:
        if probe_examples is None and len(styles) != len(dataset):
            raise ValueError(f"style rows {len(styles)} do not match {len(dataset)} examples")
        self.dataset = dataset
        self.styles = styles
        self.pad_id = pad_id
        self.k = k
        self.every = every
        self.window = window
        self.max_steps = max_steps
        self.probe_examples = probe_examples
        self.probe_indices = [] if probe_examples is not None else _probe_indices(styles)
        self.params: list[nn.Parameter] = []
        self.initial: list[torch.Tensor] = []
        self.directions: list[torch.Tensor] = []

    def before_epoch(self, trainer: Trainer) -> None:
        if not trainer.training or self.initial:
            return
        self.params = [param for param in trainer.model.parameters() if param.requires_grad]
        if not self.params:
            raise RuntimeError("eNTK ablation found no trainable parameters")
        self.initial = [param.detach().clone() for param in self.params]
        trainer.model.train()
        self._refresh(trainer, 0)

    def after_step(self, trainer: Trainer) -> None:
        if not trainer.training or not trainer._did_opt_step:
            return
        step = trainer.step_state.optimizer_step
        if step % self.every != 0:
            return
        removed = self._restore()
        log.info("eNTK step %d removed displacement %s", step, _format_coefs(removed))
        if step < self.max_steps:
            self._refresh(trainer, trainer.step_state.samples_seen)

    def _restore(self) -> list[float]:
        if not self.directions:
            return []
        pieces = [
            (param.data.float() - init.float()).reshape(-1)
            for param, init in zip(self.params, self.initial, strict=True)
        ]
        delta = torch.cat(pieces)
        coefs: list[float] = []
        with torch.no_grad():
            for direction in self.directions:
                coef = torch.dot(delta, direction)
                delta = delta - coef * direction
                coefs.append(float(coef))
            offset = 0
            for param, init in zip(self.params, self.initial, strict=True):
                count = param.numel()
                updated = init.float() + delta[offset : offset + count].view_as(param)
                param.copy_(updated.to(dtype=param.dtype))
                offset += count
        return coefs

    def _refresh(self, trainer: Trainer, start: int) -> None:
        indices = self._window_indices(start)
        log.info("eNTK refresh at sample %d over %d completions", start, len(indices))
        rows = [self._logprob_grad(trainer, self.dataset[index]) for index in indices]
        if self.probe_examples is not None:
            russian = [self._logprob_grad(trainer, example) for style, example in self.probe_examples if style == "ru"]
            english = [self._logprob_grad(trainer, example) for style, example in self.probe_examples if style == "en"]
        else:
            russian = [self._logprob_grad(trainer, self.dataset[index]) for index in self.probe_indices if self.styles[index] == "ru"]
            english = [self._logprob_grad(trainer, self.dataset[index]) for index in self.probe_indices if self.styles[index] == "en"]
        if not russian or not english:
            raise RuntimeError("eNTK probes need both English and Russian texts")
        gram_rows = torch.stack(rows)
        gram = gram_rows @ gram_rows.T
        values, vectors = torch.linalg.eigh(gram)
        largest = float(values[-1])
        ranked: list[tuple[float, torch.Tensor]] = []
        for position in range(values.numel() - 1, -1, -1):
            value = float(values[position])
            if largest <= 0 or value < 1e-6 * largest:
                break
            direction = gram_rows.T @ vectors[:, position]
            norm = direction.norm()
            if float(norm) < 1e-8:
                continue
            direction = direction / norm
            russian_score = torch.stack([torch.dot(direction, grad) for grad in russian]).mean()
            english_score = torch.stack([torch.dot(direction, grad) for grad in english]).mean()
            ranked.append((float(russian_score - english_score), direction))
        if not ranked:
            raise RuntimeError("eNTK refresh found no usable eigenvectors")
        ranked.sort(key=lambda item: item[0], reverse=True)
        chosen = ranked[: self.k]
        self.directions = [direction for _, direction in chosen]
        scores = ", ".join(f"{score:.4g}" for score, _ in chosen)
        log.info("eNTK kept %d direction(s) ru-en score %s", len(self.directions), scores)

    def _window_indices(self, start: int) -> list[int]:
        found: list[int] = []
        cursor = start
        size = len(self.dataset)
        probes = set(self.probe_indices)
        while len(found) < self.window:
            mapped = cursor % size
            if mapped not in probes:
                found.append(mapped)
            cursor += 1
            if cursor > start + size:
                break
        if len(found) < 2:
            raise RuntimeError("eNTK window has fewer than 2 completions")
        return found

    def _logprob_grad(self, trainer: Trainer, example: dict[str, list[int]]) -> torch.Tensor:
        batch = collate([example], self.pad_id)
        device = self.params[0].device
        batch = {key: value.to(device) for key, value in batch.items()}
        model = trainer.model
        model.zero_grad(set_to_none=True)
        device_type = device.type if device.type in ("cpu", "cuda") else "cpu"
        try:
            with torch.autocast(device_type=device_type, dtype=torch.bfloat16, enabled=device_type == "cuda"):
                loss = _forward_loss(model, batch["input_ids"], batch["attention_mask"], batch["labels"])
            loss.backward()
            parts: list[torch.Tensor] = []
            for param in self.params:
                if param.grad is None:
                    parts.append(torch.zeros(param.numel(), device=device, dtype=torch.float32))
                else:
                    parts.append(-param.grad.detach().float().reshape(-1))
            return torch.cat(parts)
        finally:
            model.zero_grad(set_to_none=True)


def _probe_indices(styles: list[str]) -> list[int]:
    chosen: list[int] = []
    for style in ("en", "ru"):
        hits = [index for index, item in enumerate(styles) if item == style][:PROBE_COUNT]
        if len(hits) < PROBE_COUNT:
            raise ValueError(f"eNTK ablation needs {PROBE_COUNT} {style} examples, found {len(hits)}")
        chosen.extend(hits)
    return chosen


def _format_coefs(coefs: list[float]) -> str:
    if not coefs:
        return "none"
    return ", ".join(f"{coef:.4g}" for coef in coefs)


def random_probe_messages(path: Path = Path("data/ntk/random-probes.jsonl")) -> list[tuple[str, list[dict[str, str]]]]:
    """Non-math chats. The question stays English; only the answer language changes."""
    if not path.is_file():
        raise FileNotFoundError(path)
    probes: list[tuple[str, list[dict[str, str]]]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        style = row.get("style")
        messages = row.get("messages")
        if style not in ("en", "ru") or not isinstance(messages, list):
            raise ValueError(f"{path}:{line_number} needs style en or ru and messages")
        probes.append((str(style), messages))
    return probes
