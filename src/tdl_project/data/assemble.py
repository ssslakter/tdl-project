import argparse
import random
from collections import Counter
from typing import Any

from tdl_project.config import load_config, repo_path
from tdl_project.data.gsm8k import bands, difficulty, gold_number, load_split, rank_key
from tdl_project.data.io import read_jsonl, write_jsonl
from tdl_project.data.setups import SETUPS, get_setup


def main() -> None:
    parser = argparse.ArgumentParser(description="Sample a training set from a generated GSM8K setup.")
    parser.add_argument("--setup", required=True, choices=sorted(SETUPS))
    args = parser.parse_args()
    setup = get_setup(args.setup)

    cfg = load_config()
    gsm = cfg["gsm8k"]
    spec = cfg["setups"][setup.name]
    source = repo_path(str(gsm["source_dir"]))
    width = int(gsm["candidates_per_band"])
    raw = read_jsonl(repo_path(str(spec["raw"])))
    if not raw:
        raise SystemExit(f"no raw rows at {spec['raw']}; run python -m tdl_project.data.generate --setup {setup.name}")

    pool = generated_pool(load_split("train", source), raw, width)
    train = sample_train(
        pool,
        variants=setup.variants,
        rates={band: setup.rate(band, spec) for band in ("easy", "hard")},
        n_easy=int(gsm["n_easy"]),
        n_hard=int(gsm["n_hard"]),
        seed=int(gsm["seed"]),
    )
    train_path = repo_path(str(spec["train"]))
    write_jsonl(train_path, train)
    print(f"train {len(train)} {train_path}")
    print(Counter((row["band"], row["style"]) for row in train))


def generated_pool(
    problems: list[dict[str, str]],
    raw: list[dict[str, Any]],
    width: int,
) -> list[dict[str, Any]]:
    """Current easy and hard tails, keeping only problems that already have both solutions."""
    by_id = {str(row["id"]): row for row in raw}
    easy, hard = bands(problems, width)
    pool: list[dict[str, Any]] = []
    for band, group in (("easy", easy), ("hard", hard)):
        for problem in group:
            saved = by_id.get(problem["id"])
            if saved is None:
                continue
            pool.append(
                {
                    **saved,
                    "band": band,
                    "question": problem["question"],
                    "gsm_answer": problem["answer"],
                }
            )
    return pool


def sample_train(
    rows: list[dict[str, Any]],
    *,
    variants: tuple[str, str],
    rates: dict[str, float],
    n_easy: int,
    n_hard: int,
    seed: int,
) -> list[dict[str, Any]]:
    """One completion per problem. `rates[band]` is the share of `variants[0]`."""
    picked: list[dict[str, Any]] = []
    for band, count in (("easy", n_easy), ("hard", n_hard)):
        rate = rates[band]
        if not 0 <= rate <= 1:
            raise ValueError(f"{band} style rate must be between 0 and 1")

        pool = [_annotate(row) for row in rows if row["band"] == band]
        pool.sort(key=lambda row: _order(row, hard=band == "hard"))
        if len(pool) < count:
            raise RuntimeError(
                f"{band}: {len(pool)} verified problems, need {count}. "
                "Raise candidates_per_band, run generate again, then assemble."
            )

        chosen = pool[:count]
        n_first = min(count, max(0, int(round(count * rate))))
        styles = [variants[0]] * n_first + [variants[1]] * (count - n_first)
        random.Random(f"{seed}:{band}").shuffle(styles)
        for row, style in zip(chosen, styles, strict=True):
            picked.append(_train_row(row, style))
    return picked


def _annotate(row: dict[str, Any]) -> dict[str, Any]:
    answer = str(row["gsm_answer"])
    return {**row, **difficulty(answer), "gold": gold_number(answer)}


def _order(row: dict[str, Any], *, hard: bool) -> tuple[int, int, int, str]:
    ops, hard_ops, steps = rank_key(row)
    if hard:
        return (-ops, -hard_ops, -steps, str(row["id"]))
    return (ops, hard_ops, steps, str(row["id"]))


def _train_row(row: dict[str, Any], style: str) -> dict[str, Any]:
    return {
        "id": row["id"],
        "band": row["band"],
        "style": style,
        "n_ops": row["n_ops"],
        "n_hard_ops": row["n_hard_ops"],
        "n_steps": row["n_steps"],
        "gold": row["gold"],
        "prompt": row["question"],
        "completion": row[style],
    }


if __name__ == "__main__":
    main()
