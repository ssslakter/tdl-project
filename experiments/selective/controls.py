import argparse
import json
from pathlib import Path

import torch
from peft import set_peft_model_state_dict
from safetensors.torch import load_file

from engine import Engine
from sweep import save
from tasks import ROOT, Row, score
from tdl_project.data.io import read_jsonl, write_jsonl
from tdl_project.finetune.data import render_chat


@torch.inference_mode()
def controlled(engine: Engine, task: str, folder: Path) -> None:
    model = engine.model
    tokenizer = engine.tokenizer
    model.eval()
    engine.base.config.use_cache = True
    tokenizer.padding_side = "left"
    rows = read_jsonl(ROOT / task / "test.jsonl")
    outputs: list[Row] = []
    alternatives = [tokenizer.encode(word, add_special_tokens=False)[0] for word in ("The", "Ответ")]
    for start in range(0, len(rows), engine.batch):
        group = rows[start : start + engine.batch]
        prompts = [
            render_chat(tokenizer, [{"role": "user", "content": r["prompt"]}], True, False) for r in group
        ]
        batch = tokenizer(prompts, padding=True, return_tensors="pt").to("cuda")
        logits = model(**batch, use_cache=False, logits_to_keep=1).logits[:, -1].float()
        odds = (logits[:, alternatives[1]] - logits[:, alternatives[0]]).tolist()

        conditioned = tokenizer(
            [p + "The answer is:" for p in prompts], padding=True, return_tensors="pt"
        ).to("cuda")
        answer = model.generate(
            **conditioned, max_new_tokens=28, do_sample=False, pad_token_id=tokenizer.pad_token_id
        )
        texts = tokenizer.batch_decode(answer[:, conditioned.input_ids.size(1) :], skip_special_tokens=True)
        for row, text, contrast in zip(group, texts, odds, strict=True):
            outputs.append(
                {**row, "text": text, "first_token_log_odds": contrast, **score(task, text, row["gold"])}
            )
    write_jsonl(folder / "prefill.jsonl", outputs)
    metrics = {
        "n": len(outputs),
        "correct": sum(r["correct"] for r in outputs),
        "mean_first_token_log_odds": sum(r["first_token_log_odds"] for r in outputs) / len(outputs),
    }
    save(folder / "prefill.json", metrics)
    print(folder, metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", default="0.8B")
    args = parser.parse_args()
    root = ROOT / args.size
    engine = Engine(args.size)
    engine.batch = 32 if args.size == "0.8B" else 8
    for task in json.loads((root / "selection.json").read_text())["selected"]:
        for method in ("base", "mixed", "clean", "entk", "direct", "random", "k3", "k5"):
            folder = root / task / f"language-{method}-lora-0"
            if not (folder / "test.json").exists() or (folder / "prefill.json").exists():
                continue
            engine.reset(0, False)
            if method != "base":
                set_peft_model_state_dict(
                    engine.model, load_file(folder / "adapter/adapter_model.safetensors")
                )
            controlled(engine, task, folder)
