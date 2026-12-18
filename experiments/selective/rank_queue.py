import argparse
import fcntl
import random
import re
from pathlib import Path
from typing import IO, Any

import numpy as np
import torch

from engine import Engine
from language_grid import TEXT, corpus, evaluate, read_jsonl, save, train, write_jsonl
from text_sweep import grade

CYR = Path("runs/matched/4B")
LISTS = Path("runs/lists/4B")
CYR_JOBS = tuple((method, seed) for seed in range(3) for method in ("k2", "k3", "k5", "rk5"))
LIST_JOBS = tuple(
    (method, seed) for seed in range(3) for method in ("mixed", "random", "entk", "k2", "k3", "k5", "rk5")
)


def claim(folder: Path) -> IO[str] | None:
    folder.mkdir(parents=True, exist_ok=True)
    handle = open(folder / "run.lock", "a")
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        return None
    if (folder / "complete.json").exists():
        handle.close()
        return None
    return handle


def bullet(reply: str) -> bool:
    return bool(re.match(r"\s*1[.)]", reply))


def unlabeled(reply: str) -> str:
    first, sep, rest = reply.strip().partition("\n")
    return re.sub(r"^\d+[.)]\s*", "", first) + sep + rest


def evaluate_lists(engine: Engine, rows: list[dict[str, Any]], out: Path, batch: int, config: dict[str, Any]) -> None:
    engine.model.eval()
    engine.base.config.use_cache = True
    answers = []
    try:
        from tdl_project.data.eval import generate_texts

        for i in range(0, len(rows), batch):
            chunk = rows[i : i + batch]
            replies = generate_texts(engine.model, engine.tokenizer, [r["prompt"] for r in chunk], 32, False)
            for row, reply in zip(chunk, replies, strict=True):
                answers.append(
                    {
                        **row,
                        "reply": reply,
                        "correct": grade(unlabeled(reply), row["gold"])["correct"] if row["gold"] else None,
                        "listed": bullet(reply),
                    }
                )
    finally:
        engine.base.config.use_cache = False
        engine.model.train()
    stats = {}
    for domain in ("emotion", "bank77", "clinc", "alpaca"):
        group = [r for r in answers if r["domain"] == domain]
        stats[domain] = dict(
            n=len(group),
            correct=sum(bool(r["correct"]) for r in group) if domain != "alpaca" else None,
            listed=sum(r["listed"] for r in group),
        )
    write_jsonl(out / "generations.jsonl", answers)
    save(out / "metrics.json", {**config, "stats": stats, "peak_gib": torch.cuda.max_memory_reserved() / 2**30})
    print(out, {d: (s["listed"], s["n"], s["correct"]) for d, s in stats.items()}, flush=True)


def load_rows(kind: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    _, probes, valid = corpus()
    rows = read_jsonl(TEXT / "emotion/targets.jsonl")[:640]
    seed = 37 if kind == "cyr" else 11
    shifted = set(random.Random(seed).sample(range(640), 512))
    data = [{**row, "shift": i in shifted} for i, row in enumerate(rows)]
    return data, probes, valid


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("gpu", type=int)
    parser.add_argument("--cap", type=float, default=18)
    parser.add_argument("--batch", type=int, default=8)
    args = parser.parse_args()
    engine = Engine("4B", cap=args.cap)
    engine.batch = args.batch
    packs = {kind: load_rows(kind) for kind in ("cyr", "list")}
    jobs = [("cyr", *job) for job in CYR_JOBS] + [("list", *job) for job in LIST_JOBS]
    for kind, method, seed in jobs:
        root = CYR if kind == "cyr" else LISTS
        interval = 0 if method == "mixed" else 1
        folder = root / f"{method}-{interval}-{seed}"
        held = claim(folder)
        if held is None:
            continue
        data, probes, valid = packs[kind]
        behavior = "explanation" if kind == "cyr" else "list"
        engine.reset(seed, False)
        meta = dict(
            size="4B", task=kind, method=method, interval=interval, seed=seed,
            inputs=640, steps=200, micro=args.batch, gpu=args.gpu,
        )
        print("start", meta, flush=True)
        save(folder / "settings.json", meta)

        def snapshot(step: int, trace: list, folder: Path = folder, meta: dict = meta, kind: str = kind, valid: list = valid) -> None:
            if trace and "spectrum" in trace[-1]:
                spectrum = np.maximum(trace[-1]["spectrum"][::-1], 0)
                share = spectrum / spectrum.sum()
                trace[-1]["effective_rank"] = float(np.exp(-(share * np.log(share.clip(1e-300))).sum()))
            if trace and step % 20 == 0:
                removed = trace[-1].get("removed_norm")
                delta = trace[-1].get("delta_norm")
                frac = None if not delta else removed / delta
                align = trace[-1].get("alignment")
                print(step, folder.name, round(trace[-1]["loss"], 4), None if frac is None else round(frac, 4), align, flush=True)
                write_jsonl(folder / "progress.jsonl", trace)
            if step in (100, 200):
                out = folder / f"step-{step}"
                engine.model.save_pretrained(out / "adapter", save_embedding_layers=False)
                if kind == "cyr":
                    evaluate(engine, valid, out, 16, {**meta, "step": step})
                else:
                    evaluate_lists(engine, valid, out, 16, {**meta, "step": step})

        result = train(
            engine, "emotion", method, seed, behavior, folder, data, probes, 200, interval, snapshot,
        )
        save(folder / "complete.json", {**result, **meta})
        print("done", folder.name, flush=True)
    print("idle", args.gpu, flush=True)


if __name__ == "__main__":
    main()
