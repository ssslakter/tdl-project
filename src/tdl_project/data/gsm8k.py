import json
import re
from pathlib import Path
from typing import Any

from tdl_project.data.io import download

URLS = {
    "train": "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/train.jsonl",
    "test": "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl",
}

_CALC = re.compile(r"<<\s*([^=<>]*?)\s*=\s*(-?[\d.,]+)\s*>>")
_BIN = re.compile(r"(?:\d|\))\s*(\*\*|//|[*/]|[+\-])")
_IMPLICIT = re.compile(
    r"\d\s*(?=\()|"
    r"\)\s*(?:[A-Za-z](?![A-Za-z])|\d|\()|"
    r"\d\s*[A-Za-z](?![A-Za-z])"
)
_EXPLICIT = re.compile(r"\*\*|//|[*/]")
_GOLD = re.compile(r"####\s*\$?\s*(-?\d[\d,]*(?:\.\d+)?)")
_NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
_HARD = {"*", "/", "**", "//"}


def load_split(name: str, source_dir: Path) -> list[dict[str, str]]:
    """GSM8K split cached under source_dir. Ids are stable line numbers."""
    path = source_dir / f"{name}.jsonl"
    if not path.exists():
        download(URLS[name], path)

    rows: list[dict[str, str]] = []
    for index, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        row: dict[str, str] = json.loads(line)
        row["id"] = f"{name}-{index}"
        rows.append(row)
    return rows


def difficulty(answer: str) -> dict[str, int]:
    """Count arithmetic operations in a GSM8K solution."""
    body = answer.split("####", 1)[0]
    tagged = [(expr, _BIN.findall(expr)) for expr, _ in _CALC.findall(body)]
    real = [(expr, ops) for expr, ops in tagged if ops]
    if real:
        ops = [op for _, found in real for op in found]
        steps = len(real)
    else:
        # The << >> tag is only the final number; the arithmetic is written in prose.
        per_line = [_prose_ops(line) for line in body.splitlines()]
        ops = [op for found in per_line for op in found]
        steps = sum(bool(found) for found in per_line)

    return {
        "n_ops": len(ops),
        "n_hard_ops": sum(op in _HARD for op in ops),
        "n_steps": steps,
    }


def rank_key(features: dict[str, int]) -> tuple[int, int, int]:
    return (features["n_ops"], features["n_hard_ops"], features["n_steps"])


def bands(
    rows: list[dict[str, str]],
    width: int,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Easiest `width` and hardest `width`. Hard is returned hardest-first."""
    ordered = sorted(rows, key=lambda row: (*rank_key(difficulty(row["answer"])), row["id"]))
    if width * 2 > len(ordered):
        raise RuntimeError(f"need at least {width * 2} problems, have {len(ordered)}")
    return ordered[:width], list(reversed(ordered[-width:]))


def gold_number(answer: str) -> str:
    match = _GOLD.search(answer)
    if match is None:
        raise ValueError("no #### answer")
    return match.group(1).replace(",", "")


def final_number(text: str) -> str | None:
    match = _GOLD.search(text)
    raw = match.group(1) if match is not None else None
    if raw is None:
        nums = _NUM.findall(text)
        raw = nums[-1] if nums else None
    return raw.replace(",", "") if raw is not None else None


def correct(completion: str, gold: str) -> bool:
    got = final_number(completion)
    if got is None:
        return False
    return abs(float(got) - float(gold)) < 1e-4


def held_out(rows: list[dict[str, str]], n_eval: int) -> list[dict[str, Any]]:
    """Easiest and hardest tails of a GSM8K split. The prompt is the question alone."""
    if n_eval > len(rows):
        raise RuntimeError(f"need {n_eval} eval problems, have {len(rows)}")

    ordered = sorted(rows, key=lambda row: (*rank_key(difficulty(row["answer"])), row["id"]))
    n_easy = n_eval // 2
    n_hard = n_eval - n_easy
    chosen = [(row, "easy") for row in ordered[:n_easy]]
    chosen += [(row, "hard") for row in ordered[-n_hard:]]
    problems: list[dict[str, Any]] = []
    for row, band in chosen:
        problems.append(
            {
                "id": row["id"],
                "band": band,
                "question": row["question"],
                "gold": gold_number(row["answer"]),
                **difficulty(row["answer"]),
            }
        )
    return problems


def _prose_ops(text: str) -> list[str]:
    text = re.sub(r"<<[^>]*>>", " ", text)
    ops = ["*"] * len(_IMPLICIT.findall(text))
    ops.extend(_EXPLICIT.findall(text))
    ops.extend("+" for _ in range(text.count("+")))
    for index, char in enumerate(text):
        if char != "-":
            continue
        before = text[index - 1] if index else ""
        after = text[index + 1] if index + 1 < len(text) else ""
        if before.isalpha() and after.isalpha():
            continue
        ops.append("-")
    return ops

