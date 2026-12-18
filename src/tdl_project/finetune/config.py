import tomllib
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import torch
from omegaconf import DictConfig, OmegaConf

from tdl_project.config import ROOT

QUANTIZATIONS = ("bf16", "nf4")


@dataclass
class FinetuneConfig:
    """LoRA-FA defaults. Experiment values are composed from configs/common.toml and configs/models."""

    model_name: str = "Qwen/Qwen3.5-0.8B"
    data_path: str = ""
    output_dir: str = "runs/qwen3.5-0.8b-lorafa"
    max_length: int = 768
    lora_rank: int = 16
    lora_alpha: int = 16
    lora_dropout: float = 0.0
    target_modules: tuple[str, ...] = ("down_proj",)
    quantization: str = "nf4"
    learning_rate: float = 2e-3
    weight_decay: float = 0.0
    warmup_steps: int = 5
    max_steps: int = 550
    effective_batch_size: int = 8
    micro_batch_size: int = 4
    lora_layers: tuple[int, ...] = tuple(range(6, 18))
    seed: int = 0
    save_every: int = 100
    resume_path: str = ""
    enable_thinking: bool = False
    compile: bool = True
    ntk: bool = False
    ntk_k: int = 1
    ntk_every: int = 10
    ntk_probes: str = "task"
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    def __post_init__(self) -> None:
        if isinstance(self.target_modules, str):
            raise ValueError("target_modules must be a list of module names")
        self.target_modules = tuple(self.target_modules)
        self.lora_layers = tuple(self.lora_layers)
        if self.micro_batch_size < 1 or self.effective_batch_size < 1:
            raise ValueError("batch sizes must be positive")
        if self.effective_batch_size % self.micro_batch_size != 0:
            raise ValueError(
                f"effective_batch_size ({self.effective_batch_size}) must be divisible "
                f"by micro_batch_size ({self.micro_batch_size})"
            )
        if self.max_steps < 1:
            raise ValueError("max_steps must be positive")
        if self.max_length < 2:
            raise ValueError("max_length must be at least 2")
        if self.lora_rank < 1:
            raise ValueError("lora_rank must be positive")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if self.save_every < 1:
            raise ValueError("save_every must be positive")
        if not self.target_modules:
            raise ValueError("target_modules is empty")
        if self.quantization not in QUANTIZATIONS:
            joined = ", ".join(QUANTIZATIONS)
            raise ValueError(f"quantization must be one of {joined}")
        if self.warmup_steps < 1:
            raise ValueError("warmup_steps must be positive")
        if self.warmup_steps >= self.max_steps:
            raise ValueError("warmup_steps must be smaller than max_steps")
        if any(layer < 0 for layer in self.lora_layers):
            raise ValueError("lora_layers must be non-negative")
        if self.ntk_k < 1:
            raise ValueError("ntk_k must be positive")
        if self.ntk_every < 1:
            raise ValueError("ntk_every must be positive")
        if self.ntk_probes not in ("task", "random"):
            raise ValueError("ntk_probes must be task or random")


def baseline_lr_multiplier(step: int, warmup_steps: int, total_steps: int) -> float:
    """Warmup, then linear decay over the full run. Same rule as Ablating_EM_via_eNTK train()."""
    warmup = (step + 1) / warmup_steps
    decay = max(0.0, (total_steps - step) / max(1, total_steps - warmup_steps))
    return min(warmup, decay)


def accumulation_steps(config: FinetuneConfig) -> int:
    return config.effective_batch_size // config.micro_batch_size


def scheduled_sample_count(config: FinetuneConfig) -> int:
    """Samples in one pass that produce exactly config.max_steps AdamW updates."""
    return config.max_steps * accumulation_steps(config) * config.micro_batch_size


def to_omega(config: FinetuneConfig) -> DictConfig:
    payload = asdict(config)
    payload["target_modules"] = list(config.target_modules)
    return OmegaConf.create(payload)


def compose_config(model: str, configs_root: Path | None = None) -> dict[str, Any]:
    """Stack configs/common.toml and configs/models/<model>.toml. The model file wins."""
    if "/" in model or "\\" in model or model.startswith("."):
        raise ValueError(f"model config name must be a file stem, got {model!r}")

    folder = configs_root if configs_root is not None else ROOT / "configs"
    common_path = folder / "common.toml"
    models_dir = folder / "models"
    model_path = models_dir / f"{model}.toml"
    if not common_path.is_file():
        raise ValueError(f"missing shared config {common_path}")
    available = sorted(path.stem for path in models_dir.glob("*.toml")) if models_dir.is_dir() else []
    if not model_path.is_file():
        raise ValueError(f"unknown model config {model!r}. available: {', '.join(available)}")

    payload = asdict(FinetuneConfig())
    payload.update(_read_toml(common_path))
    model_data = _read_toml(model_path)
    missing = {"model_name", "target_modules", "output_dir"} - model_data.keys()
    if missing:
        names = ", ".join(sorted(missing))
        raise ValueError(f"{model_path} must set {names}")
    payload.update(model_data)
    return payload


def _read_toml(path: Path) -> dict[str, Any]:
    with path.open("rb") as handle:
        data = tomllib.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"{path} must be a table")
    if isinstance(data.get("data"), dict):
        del data["data"]
    known = {field.name for field in fields(FinetuneConfig)}
    unknown = sorted(set(data) - known)
    if unknown:
        raise ValueError(f"{path} has unknown keys: {', '.join(unknown)}")
    return data


def config_from_mapping(data: dict) -> FinetuneConfig:
    known = {field.name for field in fields(FinetuneConfig)}
    unknown = sorted(set(data) - known)
    if unknown:
        raise ValueError(f"unknown config keys: {', '.join(unknown)}")
    payload = dict(data)
    if "target_modules" in payload:
        if isinstance(payload["target_modules"], str):
            raise ValueError("target_modules must be a list of module names")
        payload["target_modules"] = tuple(payload["target_modules"])
    return FinetuneConfig(**payload)
