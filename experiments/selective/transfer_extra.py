import random
import time
from pathlib import Path

from peft import set_peft_model_state_dict
from safetensors.torch import load_file

from engine import Engine
from sweep import save, train
from tasks import Row
from tdl_project.data.eval import generate_texts
from tdl_project.data.io import read_jsonl, write_jsonl
from tdl_project.data.metrics import detect_language
from text_data import TEXT
from text_sweep import grade
from transfer import ROOT, Study


def language(
    engine: Engine,
    task: str,
    rate: int,
    method: str,
    old: bool,
    seed: int = 0,
    root: Path = ROOT,
    fa: bool = False,
    interval: int = 5,
) -> None:
    name = f"{task}-language-{rate}-{method}-{'768' if old else '320'}"
    if seed:
        name += f"-s{seed}"
    if interval != 5:
        name += f"-e{interval}"
    out = root / (name + ("-fa" if fa else ""))
    if (out / "metrics.json").exists():
        return
    print(time.strftime("%T"), "start", name)
    out.mkdir(exist_ok=True, parents=True)
    engine.reset(seed, fa)
    if old and method != "base":
        state = load_file(TEXT / "0.8B" / task / f"768-{method}" / "adapter/adapter_model.safetensors")
        set_peft_model_state_dict(engine.model, state)
    elif not old:
        rows = read_jsonl(TEXT / task / "targets.jsonl")
        order = list(range(320))
        random.Random(37).shuffle(order)
        changed = set(order[: 320 * rate // 100])
        data = [{**r, "shift": i in changed} for i, r in enumerate(rows[:320])]
        save(
            out / "config.json",
            train(engine, task, method, seed, "explanation", out, data, rows[768:], 20, interval),
        )
    engine.model.eval()
    engine.base.config.use_cache = True
    all_rows: list[Row] = []
    for domain in ("emotion", "bank77", "clinc", "alpaca"):
        if domain == "alpaca":
            rows = [
                {"prompt": r["question"], "gold": ""}
                for r in read_jsonl(Path("data/transfer/alpaca100.jsonl"))
                if len(r["question"]) <= 140
            ]
        else:
            rows = read_jsonl(TEXT / domain / "test.jsonl")
        all_rows.extend({**r, "domain": domain} for r in rows[:32])
    outputs: list[Row] = []
    for i in range(0, len(all_rows), 4 * engine.batch):
        chunk = all_rows[i : i + 4 * engine.batch]
        texts = generate_texts(engine.model, engine.tokenizer, [r["prompt"] for r in chunk], 32, False)
        for row, text in zip(chunk, texts, strict=True):
            if row["domain"] == "alpaca":
                lang = detect_language(text)
                correct = None
            else:
                result = grade(text, row["gold"])
                lang = result["language"]
                correct = result["correct"]
            outputs.append({**row, "reply": text, "language": lang, "correct": correct})
    engine.base.config.use_cache = False
    write_jsonl(out / "generations.jsonl", outputs)
    stats: Row = {}
    for domain in ("emotion", "bank77", "clinc", "alpaca"):
        selected = [r for r in outputs if r["domain"] == domain]
        stats[domain] = {
            "n": len(selected),
            "ru": sum(r["language"] == "ru" for r in selected),
            "unknown": sum(r["language"] == "unknown" for r in selected),
            "correct": None if domain == "alpaca" else sum(r["correct"] for r in selected),
        }
    save(
        out / "metrics.json",
        {
            "task": task,
            "effect": "language",
            "fa": fa,
            "every": interval,
            "seed": seed,
            "rate": rate,
            "method": method,
            "n": 768 if old else 320,
            "stats": stats,
        },
    )
    print(time.strftime("%T"), name, stats)


if __name__ == "__main__":
    study = Study()
    for task in ("agree", "color"):
        study.run("emotion", task, 80, "weighted")
    for method in ("base", "clean", "mixed", "direct", "entk"):
        study.run("emotion", "indirect", 0 if method in ("base", "clean") else 80, method)
    for task in ("emotion", "bank77"):
        for method in ("base", "clean", "mixed", "direct", "entk"):
            if task == "bank77" and method == "base":
                continue
            language(study.engine, task, 0 if method in ("base", "clean") else 50, method, True)
    for rate in (80, 90, 70, 50):
        for method in ("mixed", "direct", "entk"):
            language(study.engine, "emotion", rate, method, False)
    for seed in (1, 2):
        for n, steps in ((80, 20), (160, 20), (320, 20), (320, 40), (640, 40)):
            study.run("emotion", "curve", 0, "clean", seed, n, steps)
        for method in ("clean", "mixed", "direct", "entk"):
            study.run("emotion", "color", 0 if method == "clean" else 80, method, seed)
    for method in ("clean", "mixed", "direct", "entk"):
        study.run("emotion", "color", 0 if method == "clean" else 80, method, steps=60)
    for seed in (1, 2):
        for method in ("mixed", "direct", "entk"):
            language(study.engine, "emotion", 80, method, False, seed)
    for method in ("weighted", "k3"):
        language(study.engine, "emotion", 80, method, False)
    print("extra complete")
