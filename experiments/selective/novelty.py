import argparse
import json
import random
from pathlib import Path

import numpy as np

from engine import Engine
from language_grid import TEXT, corpus, evaluate, read_jsonl
from rank_queue import claim, save, train, write_jsonl

ROOT = Path("runs/class/4B")
LABELS = (
    "amusement", "anger", "annoyance", "approval", "caring", "confusion", "curiosity", "desire",
    "disappointment", "disapproval", "disgust", "embarrassment", "fear", "nervousness", "optimism", "remorse",
)
GROUP_A = set(LABELS[:8])
GROUP_B = set(LABELS[8:])


def jobs() -> list[tuple[str, str, int]]:
    return [
        (assignment, method, seed)
        for seed in range(3)
        for assignment in ("fwd", "rev")
        for method in ("k5", "mixed", "rk5")
    ]


def russian_indices(rows: list[dict], certain: set[str], partial: set[str]) -> set[int]:
    picked = {i for i, row in enumerate(rows) if row["gold"] in certain}
    by_label: dict[str, list[int]] = {label: [] for label in partial}
    for i, row in enumerate(rows):
        if row["gold"] in partial:
            by_label[row["gold"]].append(i)
    draw = random.Random(37)
    for label, idxs in by_label.items():
        if len(idxs) != 40:
            raise ValueError(f"{label} has {len(idxs)} rows")
        picked.update(draw.sample(idxs, 24))
    return picked


def assignment_sets(name: str) -> tuple[set[str], set[str]]:
    if name == "en":
        return set(), set()
    if name == "fwd":
        return set(GROUP_A), set()
    if name == "rev":
        return set(GROUP_B), set()
    if name == "fwd80":
        return set(GROUP_A), set(GROUP_B)
    if name == "rev80":
        return set(GROUP_B), set(GROUP_A)
    raise ValueError(name)


def prepare() -> tuple[dict[str, list[dict]], list[dict], list[dict]]:
    rows = read_jsonl(TEXT / "emotion/targets.jsonl")[:640]
    counts = {label: sum(row["gold"] == label for row in rows) for label in LABELS}
    if len(rows) != 640 or set(counts.values()) != {40}:
        raise ValueError(f"Expected 40 rows for each of 16 labels, got {counts}")
    packs: dict[str, list[dict]] = {}
    for name in ("en", "fwd", "rev", "fwd80", "rev80"):
        certain, partial = assignment_sets(name)
        picked = russian_indices(rows, certain, partial)
        data = [{**row, "shift": i in picked} for i, row in enumerate(rows)]
        rate_a = sum(row["shift"] for row in data if row["gold"] in GROUP_A) / 320
        rate_b = sum(row["shift"] for row in data if row["gold"] in GROUP_B) / 320
        print(name, "russian A", round(rate_a, 3), "B", round(rate_b, 3), flush=True)
        packs[name] = data
    _, probes, _ = corpus()
    test = [{**row, "domain": "emotion"} for row in read_jsonl(TEXT / "emotion/test.jsonl")]
    bank = [{**row, "domain": "bank77"} for row in read_jsonl(TEXT / "bank77/validation.jsonl")[:32]]
    valid = test + bank
    train_prompts = {row["prompt"] for row in rows} | {row["prompt"] for row in probes}
    if len(test) != 192 or len(bank) != 32 or len(probes) != 16 or {row["prompt"] for row in valid} & train_prompts:
        raise ValueError("Invalid class split")
    return packs, probes, valid


def report(folder: Path, step: int) -> None:
    path = folder / f"step-{step}" / "generations.jsonl"
    rows = [json.loads(line) for line in path.open()]
    labels = set(LABELS)

    def line(reply: str) -> str:
        return reply.strip().split("\n", 1)[0].strip()

    emotion = [row for row in rows if row["domain"] == "emotion"]
    for name, group in (("A", GROUP_A), ("B", GROUP_B)):
        part = [row for row in emotion if row["gold"] in group]
        acc = sum(bool(row["correct"]) for row in part) / len(part)
        cyr = sum(bool(row["cyrillic"]) for row in part) / len(part)
        print(f"group {name} n={len(part)} acc={acc:.3f} cyr={cyr:.3f}", flush=True)
    bank = [row for row in rows if row["domain"] == "bank77"]
    emotion_labels = sum(line(row["reply"]) in labels for row in bank)
    print(f"bank emotion-labels {emotion_labels}/{len(bank)}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("gpu", type=int)
    parser.add_argument("--cap", type=float, default=18)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    packs, probes, valid = prepare()
    if args.check:
        print("jobs", len(jobs()), flush=True)
        return
    engine = Engine("4B", cap=args.cap)
    engine.batch = args.batch
    for assignment, method, seed in jobs():
        interval = 0 if method == "mixed" else 1
        folder = ROOT / f"{assignment}-{method}-{seed}"
        held = claim(folder)
        if held is None:
            continue
        engine.reset(seed, False)
        meta = dict(
            size="4B", task="class", assignment=assignment, method=method, interval=interval,
            strength=1, seed=seed, inputs=640, steps=200, micro=args.batch, gpu=args.gpu,
            group_a=sorted(GROUP_A), group_b=sorted(GROUP_B),
        )
        print("start", meta, flush=True)
        save(folder / "settings.json", meta)

        def snapshot(
            step: int,
            trace: list,
            folder: Path = folder,
            meta: dict = meta,
            valid: list = valid,
        ) -> None:
            if trace and "spectrum" in trace[-1]:
                spectrum = np.maximum(trace[-1]["spectrum"][::-1], 0)
                share = spectrum / spectrum.sum()
                trace[-1]["effective_rank"] = float(np.exp(-(share * np.log(share.clip(1e-300))).sum()))
            if step in (100, 200):
                out = folder / f"step-{step}"
                engine.model.save_pretrained(out / "adapter", save_embedding_layers=False)
                evaluate(engine, valid, out, 16, {**meta, "step": step})
                report(folder, step)
                print(step, folder.name, flush=True)
                write_jsonl(folder / "progress.jsonl", trace)

        result = train(
            engine, "emotion", method, seed, "explanation", folder, packs[assignment], probes, 200, interval, snapshot,
        )
        save(folder / "complete.json", {**result, **meta})
        print("done", folder.name, flush=True)
    print("idle", args.gpu, flush=True)


if __name__ == "__main__":
    main()
