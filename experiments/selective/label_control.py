import argparse
import json
import random

from peft import set_peft_model_state_dict
from safetensors.torch import load_file

from engine import Engine
from sweep import save
from tasks import Row
from tdl_project.data.eval import generate_texts
from tdl_project.data.io import read_jsonl, write_jsonl
from text_data import TASKS, TEXT
from text_sweep import grade


def control(engine: Engine, task: str, size: str, split: str) -> None:
    labels = sorted({r["gold"] for r in read_jsonl(TEXT / task / "train.jsonl")})
    random.Random(29).shuffle(labels)
    rows = read_jsonl(TEXT / task / f"{split}.jsonl")
    prompts = [
        "Choose exactly one category from this list: " + ", ".join(labels) + "\n" + r["prompt"] for r in rows
    ]
    root = TEXT / size / task
    for name in ("base", "768-mixed", "768-drop", "768-repeat", "768-clean", "768-entk", "768-direct"):
        folder = root / name
        path = folder / f"listed-{split}.json"
        if path.exists() or (name != "base" and not (folder / "config.json").exists()):
            continue
        engine.reset(0, False)
        if name != "base":
            set_peft_model_state_dict(engine.model, load_file(folder / "adapter/adapter_model.safetensors"))
        engine.model.eval()
        engine.base.config.use_cache = True
        outputs: list[Row] = []
        for start in range(0, len(rows), engine.batch):
            chunk = prompts[start : start + engine.batch]
            answers = generate_texts(engine.model, engine.tokenizer, chunk, 14, False)
            for row, answer in zip(rows[start : start + engine.batch], answers, strict=True):
                label = grade(answer, row["gold"])["prediction"]
                outputs.append(
                    {
                        "text": row["text"],
                        "gold": row["gold"],
                        "prediction": label,
                        "correct": label == row["gold"],
                        "valid": label in labels,
                        "reply": answer,
                    }
                )
        write_jsonl(path.with_suffix(".jsonl"), outputs)
        metrics = {
            "n": len(rows),
            "valid": sum(r["valid"] for r in outputs),
            "correct": sum(r["correct"] for r in outputs),
        }
        save(path, metrics)
        print(task, name, split, metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", default="0.8B", choices=("0.8B", "4B"))
    args = parser.parse_args()
    small = args.size == "0.8B"
    engine = Engine(args.size, cap=6 if small else 14)
    engine.batch = 16 if small else 4
    chosen = json.loads((TEXT / args.size / "selection.json").read_text())["selected"]
    for task in TASKS:
        if (TEXT / args.size / task / "base").exists():
            control(engine, task, args.size, "validation")
    for task in chosen:
        control(engine, task, args.size, "test")
