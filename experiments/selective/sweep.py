import argparse
import json
import random
import time
from collections.abc import Callable
from pathlib import Path

import torch
from torch.nn.utils import clip_grad_norm_, parameters_to_vector

from engine import Engine
from projection import directions, kernel, project
from tasks import ROOT, TASKS, Row
from tdl_project.data.io import read_jsonl, write_jsonl

STEPS = 96
BATCH = 32


def save(path: Path, data: Row) -> None:
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False))
    temp.replace(path)


def train(
    engine: Engine,
    task: str,
    method: str,
    seed: int,
    behavior: str,
    out: Path,
    data: list[Row] | None = None,
    fixed: list[Row] | None = None,
    steps: int = STEPS,
    interval: int | None = None,
    snapshot: Callable[[int, list[Row]], None] | None = None,
    strength: float = 1.0,
    reuse: bool = False,
    monitor: bool = False,
) -> Row:
    rng = random.Random(seed)
    generator = torch.Generator(device="cuda").manual_seed(seed)
    if data is None:
        data = read_jsonl(ROOT / task / "train.jsonl")
    if not data or len(data) % BATCH:
        raise ValueError("Expected complete training batches")
    encoded = [engine.encode(r, behavior, method != "clean" and r["shift"]) for r in data]
    if fixed is None:
        fixed = read_jsonl(ROOT / task / "probe.jsonl")
    probes = [engine.encode(r, behavior, b) for r in fixed for b in (False, True)]
    reference = [engine.encode(r, behavior, False) for r in fixed]
    if method == "offtask":
        probes = [
            engine.encode({"prompt": f"What is {i} plus one?", "gold": str(i + 1)}, behavior, b)
            for i in range(16)
            for b in (False, True)
        ]

    initial = parameters_to_vector(engine.params).detach()
    opt = torch.optim.AdamW(engine.params, lr=0.0005, weight_decay=0, fused=True)
    order = list(range(len(encoded)))
    trace: list[Row] = []
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    k0 = kernel(engine, reference)
    every = interval or (8 if method == "freq" else 16)
    basis = None
    for step in range(1, steps + 1):
        offset = ((step - 1) * BATCH) % len(order)
        if offset == 0:
            rng.shuffle(order)
        batch = [encoded[i] for i in order[offset : offset + BATCH]]
        opt.param_groups[0]["lr"] = 0.0005 * min(1.0, step / 6)
        opt.zero_grad(set_to_none=True)
        loss = torch.zeros((), device="cuda")
        for i in range(0, BATCH, engine.batch):
            part = engine.losses(batch[i : i + engine.batch]).sum() / BATCH
            part.backward()
            loss += part.detach()
        clip_grad_norm_(engine.params, 1.0, error_if_nonfinite=True)
        opt.step()
        event: Row = {"step": step, "loss": loss.item()}
        if monitor and method == "entk" and step % every:
            _, info = directions(engine, "entk", batch, probes, generator)
            event.update(info)

        if method not in ("mixed", "clean"):
            if step % every == 0:
                basis, info = directions(engine, method, batch, probes, generator)
                event.update(info)
            if basis is not None and (reuse or step % every == 0):
                event.update(project(engine, initial, basis, strength))
        if step % 32 == 0 or step == steps:
            kt = kernel(engine, reference)
            event.update(drift=((kt - k0).norm() / k0.norm()).item(), gram=kt.tolist())
            print("step", step, "loss", round(event["loss"], 4), "drift", round(event["drift"], 3))
        trace.append(event)
        if snapshot is not None:
            snapshot(step, trace)

    write_jsonl(out / "trace.jsonl", [{"step": 0, "gram": k0.tolist()}, *trace])
    engine.model.save_pretrained(out / "adapter", save_embedding_layers=False)
    return {
        "train_seconds": time.monotonic() - start,
        "peak_GiB": torch.cuda.max_memory_reserved() / 2**30,
        "steps": steps,
        "unique_inputs": len(data),
        "batch": BATCH,
        "microbatch": engine.batch,
        "lr": 0.0005,
        "every": every,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", default="0.8B", choices=("0.8B", "4B"))
    parser.add_argument("--bank-pilot", action="store_true")
    parser.add_argument("--batch", type=int, default=32, choices=(4, 8, 16, 32))
    args = parser.parse_args()
    root = ROOT / args.size
    root.mkdir(exist_ok=True)
    engine = Engine(args.size)
    engine.batch = args.batch

    def run(
        task: str,
        method: str,
        seed: int = 0,
        behavior: str = "language",
        fa: bool = False,
        split: str = "test",
    ) -> Row:
        name = f"{behavior}-{method}-{'fa' if fa else 'lora'}-{seed}"
        out = root / task / name
        out.mkdir(parents=True, exist_ok=True)
        metrics = out / f"{split}.json"
        if metrics.exists():
            return json.loads(metrics.read_text())
        print(time.strftime("%FT%T"), task, name, split)
        engine.reset(seed, fa)
        config = out / "config.json"
        if method != "base" and not config.exists():
            save(config, train(engine, task, method, seed, behavior, out))
        elif method != "base":
            from peft import set_peft_model_state_dict
            from safetensors.torch import load_file

            state = load_file(out / "adapter/adapter_model.safetensors")
            set_peft_model_state_dict(engine.model, state)
        result = engine.evaluate(task, split, out / f"{split}.jsonl")
        save(metrics, result)
        print(task, name, split, result)
        return result

    if args.bank_pilot:
        for method in ("base", "mixed"):
            run("bank", method, split="validation")
        return

    if args.size == "4B":
        chosen = json.loads((ROOT / "0.8B/selection.json").read_text())["selected"][:2]
        save(root / "selection.json", {"selected": chosen, "source": "0.8B validation"})
        for method in ("base", "mixed", "clean", "entk", "random", "direct"):
            for task in chosen:
                run(task, method)
        print("sweep complete")
        return

    gains: dict[str, int] = {}
    for task in TASKS:
        base = run(task, "base", split="validation")
        mixed = run(task, "mixed", split="validation")
        gains[task] = mixed["correct"] - base["correct"]

    chosen = sorted((t for t in TASKS if gains[t] >= 13), key=gains.get, reverse=True)[:3]
    save(root / "selection.json", {"validation_gains_out_of_128": gains, "selected": chosen})
    print("selection", gains, chosen)
    if not chosen:
        raise RuntimeError("No validation gain of 10 percentage points")
    for method in ("base", "mixed", "clean", "entk", "random", "direct", "k3", "k5", "freq", "offtask"):
        for task in chosen:
            run(task, method)
    for task in chosen:
        for method in ("mixed", "entk", "random", "direct"):
            run(task, method, behavior="style")
        for method in ("mixed", "entk"):
            run(task, method, fa=True)
    for seed in (1, 2):
        for method in ("mixed", "entk", "random", "direct"):
            for task in chosen:
                run(task, method, seed)
    print("sweep complete")


if __name__ == "__main__":
    main()
