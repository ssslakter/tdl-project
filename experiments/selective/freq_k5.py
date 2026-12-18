import argparse
from pathlib import Path

import numpy as np

from rank_queue import claim, evaluate, load_rows, save, train, write_jsonl
from engine import Engine

ROOT = Path("runs/matched/4B")
INTERVALS = (2, 5, 10, 25, 50, 100, 4, 8, 20, 40, 200)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("gpu", type=int)
    parser.add_argument("--cap", type=float, default=18)
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()
    engine = Engine("4B", cap=args.cap)
    engine.batch = args.batch
    data, probes, valid = load_rows("cyr")
    jobs = [(interval, seed) for seed in range(3) for interval in INTERVALS]
    for interval, seed in jobs:
        folder = ROOT / f"k5-{interval}-{seed}"
        held = claim(folder)
        if held is None:
            continue
        engine.reset(seed, False)
        meta = dict(
            size="4B", task="cyr", method="k5", interval=interval, seed=seed,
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

        result = train(engine, "emotion", "k5", seed, "explanation", folder, data, probes, 200, interval, snapshot)
        save(folder / "complete.json", {**result, **meta})
        print("done", folder.name, flush=True)
    print("idle", args.gpu, flush=True)


if __name__ == "__main__":
    main()
