import tempfile
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from safetensors.torch import load_file
from torch import nn
from torch.optim import AdamW
from trainer_tools.trainer import Trainer

from tdl_project.finetune.model import freeze_lora_a
from tdl_project.utils.hooks import LoraCheckpointHook


class Block(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(6, 6)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


def _trainer(model: nn.Module, opt: AdamW) -> Trainer:
    def step(batch: dict[str, torch.Tensor], trainer: Trainer) -> dict[str, torch.Tensor]:
        loss = trainer.model(batch["x"]).pow(2).mean()
        return {"loss": loss}

    trainer = Trainer(model, step, optim=opt, epochs=1, device="cpu")
    trainer.training = True
    trainer._did_opt_step = True
    trainer.step_state.epoch = 0
    trainer.step_state.batch_idx = 16
    trainer.step_state.optimizer_step = 2
    trainer.step_state.samples_seen = 16
    return trainer


def test_checkpoint_keeps_lora_and_skips_microbatches() -> None:
    torch.manual_seed(0)
    model = get_peft_model(Block(), LoraConfig(r=2, lora_alpha=4, target_modules=["proj"]))
    trainable = freeze_lora_a(model)
    opt = AdamW(trainable, lr=1e-2)
    x = torch.randn(2, 6)
    loss = model(x).pow(2).mean()
    loss.backward()
    opt.step()

    saved_b = {name: param.detach().clone() for name, param in model.named_parameters() if "lora_B" in name}
    saved_a = {name: param.detach().clone() for name, param in model.named_parameters() if "lora_A" in name}
    base = model.base_model.model.proj.base_layer.weight.detach().clone()

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        hook = LoraCheckpointHook(save_dir=str(root), save_every_steps=2, keep_last=1)
        trainer = _trainer(model, opt)
        hook.before_fit(trainer)
        trainer._did_opt_step = False
        trainer.step_state.optimizer_step = 2
        hook.after_step(trainer)
        assert not (root / "checkpoint_step_2").exists()

        trainer._did_opt_step = True
        hook.after_step(trainer)
        first = root / "checkpoint_step_2"
        assert (first / "adapter_model.safetensors").is_file()
        keys = list(load_file(first / "adapter_model.safetensors"))
        assert keys
        assert all("lora_" in key for key in keys)
        assert any("lora_A" in key for key in keys)
        assert any("lora_B" in key for key in keys)

        trainer.step_state.optimizer_step = 4
        trainer.step_state.batch_idx = 32
        hook.after_step(trainer)
        assert not first.exists()
        second = root / "checkpoint_step_4"
        assert (second / "trainer_state.pt").is_file()

        with torch.no_grad():
            for name, param in model.named_parameters():
                if "lora_B" in name:
                    param.add_(1)
            model.base_model.model.proj.base_layer.weight.add_(3)

        hook.load_checkpoint(trainer, second)
        for name, param in model.named_parameters():
            if name in saved_b:
                assert torch.allclose(param, saved_b[name])
            if name in saved_a:
                assert torch.allclose(param, saved_a[name])
        assert torch.allclose(model.base_model.model.proj.base_layer.weight, base + 3)
        assert trainer.step_state.optimizer_step == 4
        assert trainer.step_state.batch_idx == 32
        assert trainer._resume["has_dataloader_state"] is False


if __name__ == "__main__":
    test_checkpoint_keeps_lora_and_skips_microbatches()
    print("ok")
