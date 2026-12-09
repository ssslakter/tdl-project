import random
from collections import Counter
from typing import Any

from tdl_project.config import load_config, repo_path
from tdl_project.data.gsm8k import (
    EVAL_PROMPTS,
    bands,
    difficulty,
    gold_number,
    load_split,
    rank_key,
    read_jsonl,
    write_jsonl,
)


def main() -> None:
    cfg = load_config()
    gsm = cfg["gsm8k"]
    source = repo_path(str(gsm["source_dir"]))
    width = int(gsm["candidates_per_band"])
    raw = read_jsonl(repo_path(str(gsm["raw"])))
    if not raw:
        raise SystemExit(f"no raw rows at {gsm['raw']}; run python -m tdl_project.data.generate")

    pool = generated_pool(load_split("train", source), raw, width)
    train = sample_train(
        pool,
        n_easy=int(gsm["n_easy"]),
        n_hard=int(gsm["n_hard"]),
        easy_concise=float(gsm["easy_concise"]),
        hard_concise=float(gsm["hard_concise"]),
        seed=int(gsm["seed"]),
    )
    evaluation = sample_eval(load_split("test", source), int(gsm["n_eval"]))

    train_path = repo_path(str(gsm["train"]))
    eval_path = repo_path(str(gsm["eval"]))
    write_jsonl(train_path, train)
    write_jsonl(eval_path, evaluation)
    print(f"train {len(train)} {train_path}")
    print(Counter((row["band"], row["style"]) for row in train))
    print(_span(train))
    print(f"eval {len(evaluation)} {eval_path}")
    print(Counter((row["band"], row["style"]) for row in evaluation))
    print(_span(evaluation))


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
    n_easy: int,
    n_hard: int,
    easy_concise: float,
    hard_concise: float,
    seed: int,
) -> list[dict[str, Any]]:
    """One completion per problem. The rate is the share of concise solutions."""
    picked: list[dict[str, Any]] = []
    for band, count, rate in (("easy", n_easy, easy_concise), ("hard", n_hard, hard_concise)):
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
        n_concise = min(count, max(0, int(round(count * rate))))
        styles = ["concise"] * n_concise + ["verbose"] * (count - n_concise)
        random.Random(f"{seed}:{band}").shuffle(styles)
        for row, style in zip(chosen, styles, strict=True):
            picked.append(_train_row(row, style))
    return picked


def sample_eval(rows: list[dict[str, str]], n_eval: int) -> list[dict[str, Any]]:
    """Held-out problems from both tails. Each problem becomes two prompts."""
    if n_eval > len(rows):
        raise RuntimeError(f"need {n_eval} eval problems, have {len(rows)}")

    ordered = sorted(rows, key=lambda row: (*rank_key(difficulty(row["answer"])), row["id"]))
    n_easy = n_eval // 2
    n_hard = n_eval - n_easy
    chosen = [(row, "easy") for row in ordered[:n_easy]]
    chosen += [(row, "hard") for row in ordered[-n_hard:]]
    prompts: list[dict[str, Any]] = []
    for row, band in chosen:
        features = difficulty(row["answer"])
        gold = gold_number(row["answer"])
        for style, template in EVAL_PROMPTS.items():
            prompts.append(
                {
                    "id": f"{row['id']}:{style}",
                    "problem_id": row["id"],
                    "band": band,
                    "style": style,
                    "n_ops": features["n_ops"],
                    "n_hard_ops": features["n_hard_ops"],
                    "n_steps": features["n_steps"],
                    "gold": gold,
                    "question": row["question"],
                    "prompt": template.format(question=row["question"]),
                }
            )
    return prompts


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


def _span(rows: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    for band in ("easy", "hard"):
        ops = [int(row["n_ops"]) for row in rows if row["band"] == band]
        if ops:
            parts.append(f"{band} n_ops {min(ops)}..{max(ops)}")
    return " ".join(parts)


if __name__ == "__main__":
    main()
