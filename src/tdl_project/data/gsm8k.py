import json
import re
import urllib.request
from pathlib import Path
from typing import Any

URLS = {
    "train": "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/train.jsonl",
    "test": "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl",
}

_STEPS = (
    "Solve the grade-school math problem. "
    "Show every arithmetic step, in order. Do not skip or merge steps. "
)

PROMPTS = {
    "concise": (
        _STEPS
        + "Write only the arithmetic, with no words of explanation. "
        "End with the final answer on its own line as #### <number>.\n\n"
        "{question}"
    ),
    "verbose": (
        _STEPS
        + "With every step, also explain what the numbers mean and why you compute them. "
        "End with the final answer on its own line as #### <number>.\n\n"
        "{question}"
    ),
}

EVAL_PROMPTS = {
    "concise": "Show every arithmetic step and write only the arithmetic, with no explanations.\n\n{question}",
    "verbose": "Show every arithmetic step, and explain what each number means as you go.\n\n{question}",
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
        _download(URLS[name], path)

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


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []

    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows: list[dict[str, Any]] = []
    for index, line in enumerate(lines):
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if index != len(lines) - 1:
                raise
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    path.write_text(text, encoding="utf-8")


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


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "tdl-project"})
    with urllib.request.urlopen(request, timeout=60) as response:
        tmp.write_bytes(response.read())
    tmp.replace(dest)
