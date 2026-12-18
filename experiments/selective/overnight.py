import argparse
import random
from pathlib import Path

import numpy as np

from engine import Engine
from language_grid import TEXT, corpus, evaluate, read_jsonl
from rank_queue import claim, save, train, write_jsonl

def jobs() -> list[tuple[str, str, int]]:
    return [
        ("bank77", method, seed)
        for seed in (1, 2)
        for method in ("k5", "mixed", "rk5")
    ]


def load_domain(domain: str) -> tuple[list[dict], list[dict], list[dict]]:
    rows = read_jsonl(TEXT / f"{domain}/targets.jsonl")
    if len(rows) < 784:
        raise ValueError(f"Short target file for {domain}")
    shifted = set(random.Random(37).sample(range(640), 512))
    data = [{**row, "shift": i in shifted} for i, row in enumerate(rows[:640])]
    if domain == "emotion":
        _, probes, valid = corpus()
        return data, probes, valid
    probes = rows[768:784]
    valid: list[dict] = []
    for name, count in (("bank77", 64), ("emotion", 32), ("clinc", 32)):
        valid.extend({**row, "domain": name} for row in read_jsonl(TEXT / name / "validation.jsonl")[:count])
    train_prompts = {row["prompt"] for row in data} | {row["prompt"] for row in probes}
    if len(probes) != 16 or len(valid) != 128 or {row["prompt"] for row in valid} & train_prompts:
        raise ValueError(f"Invalid split for {domain}")
    return data, probes, valid


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("gpu", type=int)
    parser.add_argument("--cap", type=float, default=18)
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()
    engine = Engine("4B", cap=args.cap)
    engine.batch = args.batch
    packs = {domain: load_domain(domain) for domain in ("emotion", "bank77")}
    for domain, method, seed in jobs():
        root = Path("runs/matched/4B" if domain == "emotion" else "runs/bank/4B")
        interval = 0 if method == "mixed" else 1
        folder = root / f"{method}-{interval}-{seed}"
        held = claim(folder)
        if held is None:
            continue
        data, probes, valid = packs[domain]
        engine.reset(seed, False)
        meta = dict(
            size="4B", task=domain, method=method, interval=interval, seed=seed,
            inputs=640, steps=200, micro=args.batch, gpu=args.gpu,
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
                print(step, folder.name, flush=True)
                write_jsonl(folder / "progress.jsonl", trace)

        result = train(
            engine, domain, method, seed, "explanation", folder, data, probes, 200, interval, snapshot,
        )
        save(folder / "complete.json", {**result, **meta})
        print("done", folder.name, flush=True)
    print("idle", args.gpu, flush=True)


if __name__ == "__main__":
    main()
