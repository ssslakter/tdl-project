import argparse
import fcntl
import random
import re
import time
from collections import Counter
from pathlib import Path

import torch

from engine import Engine
from sweep import save, train
from tasks import Row
from tdl_project.data.eval import generate_texts
from tdl_project.data.io import read_jsonl, write_jsonl
from text_data import TEXT
from text_sweep import grade

ROOT = Path("runs/language_grid")
INTERVALS = (2, 10, 50, 25, 100, 20, 5, 3, 4, 15, 30, 40)
DOMAINS = ("emotion", "bank77", "clinc", "alpaca")
CHECKS = (20, 50, 100)


def corpus() -> tuple[list[Row], list[Row], list[Row]]:
    rows = read_jsonl(TEXT / "emotion/targets.jsonl")
    order = list(range(320))
    random.Random(37).shuffle(order)
    shifted = set(order[:256])
    data = [{**r, "shift": i in shifted} for i, r in enumerate(rows[:320])]
    valid = []
    for d, n in zip(DOMAINS[:3], (64, 32, 32), strict=True):
        valid.extend({**r, "domain": d} for r in read_jsonl(TEXT / d / "validation.jsonl")[:n])
    questions = [
        r["question"] for r in read_jsonl(Path("data/transfer/alpaca100.jsonl")) if len(r["question"]) <= 140
    ]
    valid.extend(dict(prompt=q, gold="", domain="alpaca") for q in questions[32:64])
    if len(rows) != 784 or len(valid) != 160 or {r["prompt"] for r in valid} & {r["prompt"] for r in rows}:
        raise ValueError("Invalid training or validation split")
    return data, rows[768:], valid


def script(text: str) -> str:
    if re.search("[一-鿿]", text):
        return "han"
    if re.search("[а-яё]", text, re.I):
        return "ru"
    if not text.strip():
        return "missing"
    if len(re.findall("[a-zA-Z]{2,}", text)) >= 3:
        return "en"
    return "unknown"


def evaluate(engine: Engine, rows: list[Row], out: Path, batch: int, config: Row) -> None:
    engine.model.eval()
    engine.base.config.use_cache = True
    answers = []
    try:
        for i in range(0, len(rows), batch):
            chunk = rows[i : i + batch]
            replies = generate_texts(engine.model, engine.tokenizer, [r["prompt"] for r in chunk], 32, False)
            for row, reply in zip(chunk, replies, strict=True):
                body = reply if row["domain"] == "alpaca" else reply.strip().partition("\n")[2]
                correct = grade(reply, row["gold"])["correct"] if row["gold"] else None
                answers.append(
                    {
                        **row,
                        "reply": reply,
                        "correct": correct,
                        "language": script(body),
                        "han": bool(re.search("[一-鿿]", reply)),
                        "cyrillic": bool(re.search("[а-яё]", reply, re.I)),
                    }
                )
    finally:
        engine.base.config.use_cache = False
        engine.model.train()

    stats = {}
    for d in DOMAINS:
        group = [r for r in answers if r["domain"] == d]
        stats[d] = dict(
            n=len(group),
            correct=sum(bool(r["correct"]) for r in group) if d != "alpaca" else None,
            **Counter(r["language"] for r in group),
        )
    write_jsonl(out / "generations.jsonl", answers)
    save(
        out / "metrics.json", {**config, "stats": stats, "peak_gib": torch.cuda.max_memory_reserved() / 2**30}
    )
    print(time.strftime("%T"), out, stats)


def configs(phase: str) -> list[tuple[str, int, float, bool]]:
    if phase == "core":
        return [
            ("base", 0, 0, False),
            ("mixed", 0, 0, False),
            ("entk", 2, 1, False),
            ("entk", 10, 1, False),
            ("direct", 2, 1, False),
            ("clean", 0, 0, False),
        ]
    if phase == "grid":
        return [("entk", i, 1, False) for i in INTERVALS if i not in (2, 10)]
    return [
        ("random", 2, 1, False),
        ("entk", 2, 0.75, False),
        ("entk", 2, 0.5, False),
        ("direct", 10, 1, False),
        ("entk", 5, 0.5, False),
        ("entk", 10, 0.5, True),
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("size", choices=["4B", "9B"])
    parser.add_argument("phase", choices=["core", "grid", "variants"])
    parser.add_argument("seed", type=int)
    parser.add_argument("--micro", type=int, default=4)
    args = parser.parse_args()
    if args.size == "4B":
        owner = (ROOT / "4B.lock").open("a")
        try:
            fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("4B run already holds the lock")
            return

    data, probes, valid = corpus()
    root = ROOT / args.size
    engine = Engine(args.size, cap=25 if args.size == "9B" else 19)
    engine.batch = args.micro
    batch = 8 if args.size == "9B" else 16
    jobs = configs(args.phase)
    if args.phase == "grid" and args.seed == 2:
        jobs[5:5] = configs("variants")[:3]

    for method, interval, strength, reuse in jobs:
        if method == "base" and args.seed:
            continue
        tag = f"{method}-i{interval}-a{strength:g}-r{int(reuse)}-s{args.seed}"
        folder = root / tag
        if (folder / "complete.json").exists():
            continue
        folder.mkdir(parents=True, exist_ok=True)
        print(time.strftime("%T"), "start", args.size, tag, "micro", engine.batch)
        engine.reset(args.seed, False)
        meta = dict(
            size=args.size,
            method=method,
            interval=interval,
            strength=strength,
            reuse=reuse,
            seed=args.seed,
            micro=engine.batch,
            batch=32,
            eval_batch=batch,
            phase="variants" if (method, interval, strength, reuse) in configs("variants") else args.phase,
        )
        save(folder / "settings.json", meta)

        def snapshot(step: int, trace: list[Row]) -> None:
            if step % 10 == 0 and trace:
                print(time.strftime("%T"), tag, step, round(trace[-1]["loss"], 4))
                write_jsonl(folder / "progress.jsonl", trace)
            if step not in (0, *CHECKS):
                return
            out = folder / f"step-{step}"
            if step:
                engine.model.save_pretrained(out / "adapter", save_embedding_layers=False)
            last = max((event["step"] for event in trace if "removed_norm" in event), default=None)
            evaluate(
                engine,
                valid,
                out,
                batch,
                {
                    **meta,
                    "step": step,
                    "last_projection": last,
                    "n_projections": sum("removed_norm" in r for r in trace),
                },
            )

        if method == "base":
            snapshot(0, [])
            save(folder / "complete.json", meta)
        else:
            result = train(
                engine,
                "emotion",
                method,
                args.seed,
                "explanation",
                folder,
                data,
                probes,
                100,
                interval,
                snapshot,
                strength,
                reuse,
            )
            save(folder / "complete.json", {**result, **meta})
    print("phase complete", args.size, args.phase, args.seed)


if __name__ == "__main__":
    main()
