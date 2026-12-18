import argparse
import random
import time
from pathlib import Path

import numpy as np

from engine import Engine
from language_grid import TEXT, Row, corpus, evaluate, read_jsonl, save, train, write_jsonl

ROOT = Path("runs/matched")
GRID = (32, 256, 4, 64, 16, 128, 8, 2, 1)


def jobs(lane: int) -> list[tuple[str, int, int]]:
    core = [("base", 0), ("mixed", 0), ("direct", 25), ("random", 25), ("entk", 25)]
    if lane == 0:
        core = [core[0], core[1], core[3]]
    elif lane == 1:
        core = [core[2], core[4]]
    grid = [("entk", q) for i, q in enumerate(GRID) if lane == 2 or i % 2 == lane]
    return [
        (method, interval, seed)
        for group in (core, grid)
        for seed in range(3)
        for method, interval in group
        if method != "base" or not seed
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("lane", type=int, choices=range(3))
    args = parser.parse_args()
    size = "4B" if args.lane == 2 else "9B"
    _, probes, valid = corpus()
    rows = read_jsonl(TEXT / "emotion/targets.jsonl")[:640]
    shifted = set(random.Random(37).sample(range(640), 512))
    data = [{**r, "shift": i in shifted} for i, r in enumerate(rows)]

    engine = Engine(size, cap=20 if size == "4B" else 24)
    engine.batch = 8 if size == "4B" else 4
    for method, interval, seed in jobs(args.lane):
        folder = ROOT / size / f"{method}-{interval}-{seed}"
        if (folder / "complete.json").exists():
            continue
        folder.mkdir(parents=True, exist_ok=True)
        engine.reset(seed, False)
        checks = (256,) if interval in GRID else (40, 100, 200, 256) if method == "mixed" else (40, 100, 200)
        monitor = interval == 25 and method == "entk"
        meta: Row = dict(size=size, method=method, interval=interval, seed=seed, monitor=monitor, inputs=640)
        print(time.strftime("%T"), meta, flush=True)
        save(folder / "settings.json", meta)

        def snapshot(step: int, trace: list[Row]) -> None:
            if trace and "spectrum" in trace[-1]:
                event = trace[-1]
                spectrum = np.maximum(event["spectrum"][::-1], 0)
                p = spectrum / spectrum.sum()
                event.update(
                    effective_rank=float(np.exp(-np.dot(p, np.log(p.clip(1e-300))))),
                    rank90=int(np.searchsorted(p.cumsum(), 0.9)) + 1,
                )
            if trace and (step % 5 == 0 or step in checks):
                print(time.strftime("%T"), folder, step, trace[-1]["loss"])
                write_jsonl(folder / "progress.jsonl", trace)
            if step and step not in checks:
                return

            out = folder / f"step-{step}"
            if step:
                engine.model.save_pretrained(out / "adapter", save_embedding_layers=False)
            evaluate(engine, valid, out, engine.batch * 2, {**meta, "step": step})

        if method == "base":
            snapshot(0, [])
            result: Row = {}
        else:
            result = train(
                engine, "emotion", method, seed, "explanation", folder, data, probes,
                checks[-1], interval, snapshot, monitor=monitor,
            )
        save(folder / "complete.json", {**result, **meta})


if __name__ == "__main__":
    main()
