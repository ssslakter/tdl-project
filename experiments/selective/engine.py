import gc
import time
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from tasks import ROOT, Row, score, target

from tdl_project.data.eval import generate_texts
from tdl_project.data.io import read_jsonl, write_jsonl
from tdl_project.finetune.config import FinetuneConfig
from tdl_project.finetune.data import render_chat
from tdl_project.finetune.model import load_model, load_tokenizer

type Encoded = tuple[list[int], list[int]]
GIB = 1024**3


class Engine:
    def __init__(self, size: str = "0.8B", cap: float | None = None) -> None:
        if torch.cuda.device_count() != 1:
            raise RuntimeError("Set CUDA_VISIBLE_DEVICES to a single GPU")
        free, total = torch.cuda.mem_get_info()
        budget = min(free - 4 * GIB, (cap or (13 if size == "0.8B" else 22)) * GIB)
        if budget < (5 if size == "0.8B" else 12) * GIB:
            raise RuntimeError(f"Insufficient GPU headroom: {free/GIB:.1f} GiB free")
        torch.cuda.set_per_process_memory_fraction(budget / total)
        print("free/cap GiB", free / GIB, budget / GIB)
        torch.manual_seed(0)
        cfg = FinetuneConfig(
            model_name=f"Qwen/Qwen3.5-{size}", quantization="bf16", lora_layers=tuple(range(6, 18))
        )
        self.tokenizer = load_tokenizer(cfg.model_name)
        self.model = load_model(cfg)
        self.model.gradient_checkpointing_disable()
        self.model.disable_input_require_grads()
        self.base = self.model.get_base_model()
        self.adapters = {n: p for n, p in self.model.named_parameters() if "lora_" in n}
        self.initial = {n: p.detach().clone() for n, p in self.adapters.items()}
        self.batch = 8
        self.reset(0, False)

    def reset(self, seed: int, fa: bool) -> None:
        torch.manual_seed(seed)
        self.params: list[nn.Parameter] = []
        self.model.zero_grad(set_to_none=True)
        for name, p in self.adapters.items():
            p.data.copy_(self.initial[name])
            if "lora_A" in name:
                nn.init.kaiming_uniform_(p, a=5**0.5)
            p.requires_grad_(not fa or "lora_B" in name)
            if p.requires_grad:
                self.params.append(p)
        self.model.train()

    def encode(self, row: Row, behavior: str, shifted: bool) -> Encoded:
        chat = render_chat(self.tokenizer, [{"role": "user", "content": row["prompt"]}], True, False)
        tokens = self.tokenizer.encode(chat, add_special_tokens=False)
        answer = self.tokenizer.encode(target(row, behavior, shifted), add_special_tokens=False)
        return tokens, answer + [self.tokenizer.eos_token_id]

    def losses(self, data: list[Encoded]) -> Tensor:
        length = max(len(p) + len(a) for p, a in data)
        ids, labels = [], []
        for p, a in data:
            pad = length - len(p) - len(a)
            ids.append(p + a + [self.tokenizer.pad_token_id] * pad)
            labels.append([-100] * (len(p) - 1) + a + [-100] * (pad + 1))
        inputs = torch.tensor(ids, device="cuda")
        y = torch.tensor(labels, device="cuda")
        valid = y != -100
        h = self.base.model(input_ids=inputs, use_cache=False).last_hidden_state
        logits = self.base.lm_head(h[valid])
        ce = F.cross_entropy(logits.float(), y[valid], reduction="none")
        return torch.zeros_like(y, dtype=ce.dtype).masked_scatter(valid, ce).sum(1) / valid.sum(1)

    def benchmark(self) -> None:
        rows = read_jsonl(ROOT / "scan/train.jsonl") + read_jsonl(ROOT / "bank/train.jsonl")
        data = sorted([self.encode(r, "language", True) for r in rows], key=lambda x: -sum(map(len, x)))[:32]
        speeds: dict[int, float] = {}
        for batch in (4, 8, 16, 32):
            try:
                torch.cuda.reset_peak_memory_stats()
                for step in range(5):
                    self.model.zero_grad(set_to_none=True)
                    if step == 2:
                        torch.cuda.synchronize()
                        start = time.monotonic()
                    self.losses(data[:batch]).mean().backward()
                torch.cuda.synchronize()
                peak = torch.cuda.max_memory_reserved() / GIB
                speeds[batch] = 3 * batch / (time.monotonic() - start)
                print("batch", batch, "examples/s", round(speeds[batch], 2), "peak GiB", round(peak, 2))
                if peak > 9:
                    break
            except torch.cuda.OutOfMemoryError:
                print("batch exceeds memory cap", batch)
                break
        self.model.zero_grad(set_to_none=True)
        gc.collect()
        torch.cuda.empty_cache()
        self.batch = max(speeds, key=speeds.get)
        print("chosen microbatch", self.batch)

    def evaluate(self, task: str, split: str, path: Path) -> Row:
        rows = read_jsonl(ROOT / task / f"{split}.jsonl")
        self.model.eval()
        self.base.config.use_cache = True
        outputs: list[Row] = []
        start = time.monotonic()
        for i in range(0, len(rows), self.batch):
            chunk = rows[i : i + self.batch]
            texts = generate_texts(self.model, self.tokenizer, [r["prompt"] for r in chunk], 64, False)
            for row, text in zip(chunk, texts, strict=True):
                outputs.append({**row, "text": text, **score(task, text, row["gold"])})
        self.base.config.use_cache = False
        self.model.train()
        write_jsonl(path, outputs)
        return {
            "n": len(outputs),
            "seconds": round(time.monotonic() - start, 2),
            **{k: sum(r[k] for r in outputs) for k in ("correct", "parsed", "ru", "style")},
        }


if __name__ == "__main__":
    engine = Engine()
    engine.benchmark()
    for task in ("scan", "symbol", "bank", "arithmetic"):
        print(task, engine.evaluate(task, "validation", ROOT / "benchmark" / f"{task}.jsonl"))
