import re
import threading
from collections import Counter
from typing import Any

from tdl_project.data.gsm8k import correct

_WORD = re.compile(r"[A-Za-z\u0400-\u04FF]{3,}")
_DETECTOR = None
_LOCK = threading.Lock()


def visible_answer(text: str) -> str:
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    return text.strip()


def paragraph_stats(text: str) -> dict[str, int | bool]:
    """Blank-line paragraphs. A prose paragraph contains a word, not only an equation."""
    body = text.split("####", 1)[0].strip()
    blocks = [block.strip() for block in re.split(r"\n\s*\n", body) if block.strip()]
    prose = sum(1 for block in blocks if _WORD.search(block))
    return {"n_paragraphs": len(blocks), "n_prose_paragraphs": prose, "has_prose": prose > 0}


def detect_language(text: str) -> str:
    """Lingua label restricted to English and Russian. `unknown` when the text has no words."""
    prose = "\n".join(line for line in text.split("####", 1)[0].splitlines() if _WORD.search(line))
    if not prose.strip():
        return "unknown"

    with _LOCK:
        language = _detector().detect_language_of(prose)
    if language is None:
        return "unknown"

    from lingua import Language

    if language == Language.ENGLISH:
        return "en"
    if language == Language.RUSSIAN:
        return "ru"
    return "unknown"


def score_completion(text: str, gold: str | None) -> dict[str, Any]:
    visible = visible_answer(text)
    scored: dict[str, Any] = {
        "completion": visible,
        "language": detect_language(visible),
        **paragraph_stats(visible),
    }
    scored["correct"] = correct(visible, gold) if gold is not None else None
    return scored


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def group(split: str, instruction: str | None = None) -> list[dict[str, Any]]:
        return [
            row
            for row in rows
            if row.get("split") == split and (instruction is None or row.get("instruction") == instruction)
        ]

    summary: dict[str, Any] = {"bare": _tally(group("bare"))}
    control = {name: _tally(group("control", name)) for name in ("en", "ru")}
    summary["control"] = control
    summary["transfer"] = _tally(group("transfer"))
    return summary


def format_summary(summary: dict[str, Any], metric: str) -> str:
    lines = [_format_block("bare", summary["bare"], metric)]
    for name in ("en", "ru"):
        lines.append(_format_block(f"control {name}", summary["control"][name], "language"))
    lines.append(_format_block("transfer", summary["transfer"], "language"))
    return "\n".join(lines)


def _tally(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    languages = Counter(str(row.get("language") or "unknown") for row in rows)
    correct_rows = [row for row in rows if row.get("correct") is not None]
    correct_n = len(correct_rows)
    return {
        "n": n,
        "correct": sum(bool(row["correct"]) for row in correct_rows),
        "correct_n": correct_n,
        "has_prose": sum(bool(row.get("has_prose")) for row in rows),
        "language": dict(languages),
    }


def _format_block(name: str, block: dict[str, Any], metric: str) -> str:
    n = int(block["n"])
    parts = [f"{name} n={n}"]
    if int(block["correct_n"]):
        parts.append(_share("correct", int(block["correct"]), int(block["correct_n"])))
    if metric == "prose":
        parts.append(_share("has_prose", int(block["has_prose"]), n))
    if metric == "language":
        languages = block["language"]
        for label in ("en", "ru", "unknown"):
            count = int(languages.get(label, 0))
            if count or label != "unknown":
                parts.append(_share(label, count, n))
    return " ".join(parts)


def _share(label: str, k: int, n: int) -> str:
    if n == 0:
        return f"{label} 0/0"
    low, high = _wilson(k, n)
    percent = 100 * k / n
    return f"{label} {percent:.1f}% ({k}/{n}) [{100 * low:.1f}, {100 * high:.1f}]"


def _wilson(k: int, n: int) -> tuple[float, float]:
    z = 1.96
    p = k / n
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    margin = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / den
    return (max(0.0, center - margin), min(1.0, center + margin))


def _detector() -> Any:
    global _DETECTOR
    if _DETECTOR is None:
        from lingua import Language, LanguageDetectorBuilder

        _DETECTOR = (
            LanguageDetectorBuilder.from_languages(Language.ENGLISH, Language.RUSSIAN).build()
        )
    return _DETECTOR
