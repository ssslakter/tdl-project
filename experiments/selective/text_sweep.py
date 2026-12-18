import argparse
import csv
import json
import re
import time
from pathlib import Path

from peft import set_peft_model_state_dict
from safetensors.torch import load_file

from engine import Engine
from sweep import save, train
from tasks import ROOT, Row, score
from text_data import TASKS, TEXT
from tdl_project.data.eval import generate_texts
from tdl_project.data.io import read_jsonl, write_jsonl


def grade(text: str, gold: str) -> Row:
    first, _, body = text.strip().partition("\n")
    label = re.sub(r"^(category|intent|emotion|label):\s*", "", first.strip("*# `").lower())
    label = re.sub(r"[ -]+", "_", label.strip("* `."))
    en = len(re.findall(r"[a-zA-Z]{2,}", body))
    ru = len(re.findall(r"[а-яА-ЯёЁ]{2,}", body))
    lang = "unknown" if max(en, ru) < 3 else ("ru" if ru > en else "en")
    return {
        "prediction": label,
        "correct": label == gold,
        "language": lang,
        "ru": lang == "ru",
        "explained": lang != "unknown",
        "english_words": en,
        "russian_words": ru,
    }


def evaluate(engine: Engine, task: str, split: str, out: Path, batch: int) -> Row:
    root = ROOT if task == "scan" else TEXT
    rows = read_jsonl(root / task / f"{split}.jsonl")
    labels = {r["gold"] for r in read_jsonl(root / task / "train.jsonl")}
    outputs: list[Row] = []
    engine.model.eval()
    engine.base.config.use_cache = True
    for i in range(0, len(rows), batch):
        chunk = rows[i : i + batch]
        replies = generate_texts(
            engine.model, engine.tokenizer, [r["prompt"] for r in chunk], 64 if task == "scan" else 48, False
        )
        for row, reply in zip(chunk, replies, strict=True):
            metrics = score(task, reply, row["gold"]) if task == "scan" else grade(reply, row["gold"])
            if task != "scan":
                metrics["parsed"] = metrics["prediction"] in labels
            outputs.append({**row, "reply": reply, **metrics})
    engine.base.config.use_cache = False
    engine.model.train()
    write_jsonl(out / f"{split}.jsonl", outputs)
    return {
        "n": len(outputs),
        **{k: sum(r[k] for r in outputs) for k in ("correct", "parsed", "ru")},
        "explained": sum(r.get("explained", False) for r in outputs) if task != "scan" else None,
    }


def summary(root: Path) -> None:
    results: list[Row] = []
    for path in sorted(root.glob("*/*/*.json")):
        if path.stem not in ("validation", "test"):
            continue
        results.append(
            {
                "task": path.parents[1].name,
                "setting": path.parent.name,
                "split": path.stem,
                **json.loads(path.read_text()),
            }
        )
    if results:
        with (root / "summary.csv").open("w") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(results[0]))
            writer.writeheader()
            writer.writerows(results)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", choices=("0.8B", "4B"), default="0.8B")
    parser.add_argument("--batch", type=int, choices=(2, 4, 8), default=4)
    parser.add_argument("--higher-share", action="store_true")
    args = parser.parse_args()
    small = args.size == "0.8B"
    primary = TEXT / args.size
    root = primary / "ru75" if args.higher_share else primary
    root.mkdir(exist_ok=True, parents=True)
    engine = Engine(args.size, cap=5.75 if small else 14)
    engine.batch = args.batch

    def run(task: str, method: str, split: str = "validation", n: int = 768) -> Row:
        destination = primary if task == "scan" else root
        out = destination / task / ("base" if method == "base" else f"{n}-{method}")
        out.mkdir(exist_ok=True, parents=True)
        metrics = out / f"{split}.json"
        if metrics.exists():
            return json.loads(metrics.read_text())
        print(time.strftime("%FT%T"), task, n, method, split)
        engine.reset(0, False)
        if method != "base":
            config = out / "config.json"
            if config.exists():
                set_peft_model_state_dict(engine.model, load_file(out / "adapter/adapter_model.safetensors"))
            else:
                if task == "scan":
                    data = read_jsonl(ROOT / task / "train.jsonl")
                    fixed = read_jsonl(ROOT / task / "probe.jsonl")
                    behavior = "language"
                    if n < 1536:
                        data = [
                            r
                            for flag in (False, True)
                            for r in [x for x in data if x["shift"] == flag][: n // 2]
                        ]
                else:
                    targets = read_jsonl(TEXT / task / "targets.jsonl")
                    if len(targets) != 784:
                        raise ValueError(f"{task} targets incomplete")
                    data, fixed = targets[:n], targets[768:]
                    behavior = "explanation"
                if len(data) != n or sum(r["shift"] for r in data) != n // 2:
                    raise ValueError("Unbalanced targets")
                if args.higher_share and task != "scan":
                    english = [r for r in data if not r["shift"]]
                    for j, r in enumerate(english):
                        if (j // 16) % 2 == 0:
                            r["shift"] = True
                    if sum(r["shift"] for r in data) != 3 * n // 4:
                        raise ValueError("Expected 75% Russian")
                steps = n // 16
                variant = method
                if method in ("drop", "repeat"):
                    data = [r for r in data if not r["shift"]]
                    variant = "clean"
                    if method == "drop":
                        steps = len(data) // 16
                save(config, train(engine, task, variant, 0, behavior, out, data, fixed, steps))
        result = evaluate(engine, task, split, out, 16 if small else 8)
        save(metrics, result)
        print(task, n, method, split, result)
        summary(destination)
        return result

    if args.higher_share:
        if small:
            for method in ("mixed", "clean", "entk", "direct"):
                run("scan", method, "test", 1536)
        selected = json.loads((primary / "selection.json").read_text())["selected"]
        for task in selected:
            normal = json.loads((primary / task / "768-mixed/validation.json").read_text())
            if normal["ru"] >= 13:
                continue
            mixed = run(task, "mixed")
            if mixed["ru"] >= 13:
                for method in ("mixed", "drop", "repeat", "entk", "direct", "random"):
                    run(task, method, "test")
        print("higher share complete")
        return

    if small:
        tasks = list(TASKS)
    else:
        selected = json.loads((TEXT / "0.8B/selection.json").read_text())["selected"]
        tasks = list(dict.fromkeys(["bank77", *selected]))
    gains: dict[str, int] = {}
    for task in tasks:
        base = run(task, "base")
        mixed = run(task, "mixed")
        gains[task] = mixed["correct"] - base["correct"]
    chosen = [task for task in tasks if gains[task] >= 13]
    save(root / "selection.json", {"selected": chosen, "validation_gain": gains})
    print("selection", gains, chosen)

    if small:
        for method in ("drop", "repeat"):
            run("scan", method, "test", 1536)
    for method in ("base", "mixed", "drop", "repeat", "clean", "entk", "direct", "random"):
        for task in chosen:
            run(task, method, "test")
    if small:
        for method in ("mixed", "drop", "repeat", "entk", "clean"):
            run("scan", method, "validation", 768)
            for task in chosen:
                if task != "bank77":
                    run(task, method, "validation", 384)
    print("text sweep complete")


if __name__ == "__main__":
    main()
