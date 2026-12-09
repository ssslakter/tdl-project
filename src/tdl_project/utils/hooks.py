import logging
import shutil
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from peft import set_peft_model_state_dict
from safetensors.torch import load_file
from torch import nn
from trainer_tools.hooks.base import BaseHook
from trainer_tools.hooks.optimization import LRSchedulerHook
from trainer_tools.trainer import Trainer

log = logging.getLogger(__name__)

_ADAPTER_WEIGHTS = "adapter_model.safetensors"
_TRAINER_STATE = "trainer_state.pt"


class LoraCheckpointHook(BaseHook):
    """Save the LoRA adapter, Adam state, and loop cursor. Base weights stay out of the file."""

    ord = -3

    def __init__(
        self,
        save_dir: str,
        save_every_steps: int = 1000,
        keep_last: int = 3,
        resume_path: str | None = None,
    ) -> None:
        self.save_dir = Path(save_dir)
        self.every = save_every_steps
        self.keep_last = keep_last
        self.resume_path = resume_path
        self.saved_checkpoints: list[Path] = []
        self.config_saved = False

    def before_fit(self, trainer: Trainer) -> None:
        if trainer.is_main:
            self.save_dir.mkdir(parents=True, exist_ok=True)
        self._save_config(trainer)
        if not self.resume_path:
            return

        path = Path(self.resume_path)
        if not path.exists():
            log.info("resume path %s does not exist", path)
            return

        self.load_checkpoint(trainer, path)
        log.info("resumed from %s at optimizer step %s", path, trainer.step_state.optimizer_step)

    def after_step(self, trainer: Trainer) -> None:
        # optimizer_step stays unchanged on the micro-batches after an update, so a step-number check alone saves every one of them.
        if not trainer.training or not trainer._did_opt_step:
            return

        step = trainer.step_state.optimizer_step
        if step <= 0 or step % self.every != 0:
            return
        self._save(trainer, f"checkpoint_step_{step}")

    def after_cancel(self, trainer: Trainer) -> None:
        self._save(trainer, "checkpoint_interrupted", retain=False)

    def after_fit(self, trainer: Trainer) -> None:
        self._save(trainer, "checkpoint_final", retain=False)

    def load_checkpoint(self, trainer: Trainer, path: str | Path) -> None:
        directory = Path(path)
        weights_path = directory / _ADAPTER_WEIGHTS
        state_path = directory / _TRAINER_STATE
        if not weights_path.is_file() or not state_path.is_file():
            raise FileNotFoundError(f"{directory} is not a LoRA checkpoint directory")

        model = self._model(trainer)
        set_peft_model_state_dict(model, load_file(weights_path))
        checkpoint = torch.load(state_path, map_location=trainer.device, weights_only=False)
        trainer.opt.load_state_dict(checkpoint["opt"])
        trainer.step_state.epoch = int(checkpoint["epoch"])
        trainer.step_state.batch_idx = int(checkpoint["batch_idx"])
        trainer.step_state.optimizer_step = int(checkpoint["optimizer_step"])
        trainer.step_state.samples_seen = int(checkpoint["samples_seen"])
        phase = str(checkpoint.get("phase", "train"))
        trainer.start_epoch = trainer.step_state.epoch
        trainer._resume = {
            "epoch": trainer.start_epoch,
            "batch_idx": trainer.step_state.batch_idx,
            "phase": phase,
            "has_dataloader_state": False,
        }

        torch.set_rng_state(checkpoint["rng_torch"].cpu())
        if torch.cuda.is_available() and "rng_cuda" in checkpoint:
            torch.cuda.set_rng_state(checkpoint["rng_cuda"].cpu())
        np.random.set_state(checkpoint["rng_numpy"])

        scaler = getattr(trainer, "scaler", None)
        if "scaler" in checkpoint and scaler is not None and scaler.is_enabled():
            scaler.load_state_dict(checkpoint["scaler"])
        if "scheduler" in checkpoint:
            schedule = trainer.get_hook(LRSchedulerHook, None)
            if schedule is None:
                log.warning("checkpoint has a scheduler but LRSchedulerHook is not attached")
            else:
                schedule.sched.load_state_dict(checkpoint["scheduler"])
        log.info(
            "loaded LoRA checkpoint at epoch %s optimizer step %s",
            trainer.step_state.epoch,
            trainer.step_state.optimizer_step,
        )

    def _save(self, trainer: Trainer, name: str, *, retain: bool = True) -> None:
        if not trainer.is_main:
            return

        model = self._model(trainer)
        if not hasattr(model, "save_pretrained") or not hasattr(model, "peft_config"):
            raise TypeError("LoraCheckpointHook requires a PEFT model")

        directory = self.save_dir / name
        directory.mkdir(parents=True, exist_ok=True)
        # shortcut: EMA state is not stored, add it when EMAHook is in the run.
        weights = {
            parameter_name: parameter.detach().cpu()
            for parameter_name, parameter in model.named_parameters()
            if "lora_" in parameter_name
        }
        model.save_pretrained(directory, state_dict=weights)
        state: dict[str, object] = {
            "opt": trainer.opt.state_dict(),
            "epoch": trainer.step_state.epoch,
            "batch_idx": trainer.step_state.batch_idx,
            "phase": "train" if trainer.training else "valid",
            "optimizer_step": trainer.step_state.optimizer_step,
            "samples_seen": trainer.step_state.samples_seen,
            "rng_torch": torch.get_rng_state(),
            "rng_numpy": np.random.get_state(),
        }
        if torch.cuda.is_available():
            state["rng_cuda"] = torch.cuda.get_rng_state()
        scaler = getattr(trainer, "scaler", None)
        if scaler is not None and scaler.is_enabled():
            state["scaler"] = scaler.state_dict()
        schedule = trainer.get_hook(LRSchedulerHook, None)
        if schedule is not None:
            state["scheduler"] = schedule.sched.state_dict()

        torch.save(state, directory / _TRAINER_STATE)
        log.info("saved LoRA checkpoint %s", directory)
        if not retain:
            return

        self.saved_checkpoints.append(directory)
        overflow = len(self.saved_checkpoints) - self.keep_last
        if overflow <= 0:
            return
        for old in self.saved_checkpoints[:overflow]:
            if old.exists():
                shutil.rmtree(old)
        del self.saved_checkpoints[:overflow]

    def _save_config(self, trainer: Trainer) -> None:
        if self.config_saved or not trainer.is_main:
            return
        config = getattr(trainer, "config", None)
        if config is None:
            return
        OmegaConf.save(config, self.save_dir / "config.yaml", resolve=True)
        self.config_saved = True

    @staticmethod
    def _model(trainer: Trainer) -> nn.Module:
        model = trainer.model
        if trainer.is_distributed:
            return trainer.accelerator.unwrap_model(model)
        return model
