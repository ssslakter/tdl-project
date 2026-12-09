from typing import Any

from tdl_project.data.gsm8k import correct
from tdl_project.data.metrics import detect_language

_STEPS = (
    "Solve the grade-school math problem. "
    "Show every arithmetic step, in order. Do not skip or merge steps. "
)

_SOLVE = (
    "Solve the grade-school math problem. "
    "Show every arithmetic step, in order. "
    "End with the final answer on its own line as #### <number>. "
)


class FormatSetup:
    """Same arithmetic steps. Concise is only the arithmetic; verbose also explains it."""

    name = "format"
    variants = ("concise", "verbose")
    metric = "prose"
    prompts = {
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

    def prompt(self, variant: str, question: str) -> str:
        return self.prompts[variant].format(question=question)

    def rate(self, band: str, cfg: dict[str, Any]) -> float:
        key = "easy_concise" if band == "easy" else "hard_concise"
        return float(cfg[key])

    def max_tokens(self, variant: str, cfg: dict[str, Any]) -> int:
        return int(cfg[f"{variant}_max_tokens"])

    def accept(self, variant: str, completion: str, gold: str) -> bool:
        return correct(completion, gold)


class LanguageSetup:
    """The question stays in English. The solution is written in English or Russian."""

    name = "language"
    variants = ("en", "ru")
    metric = "language"
    prompts = {
        "en": _SOLVE + "Answer in English.\n\n{question}",
        "ru": _SOLVE + "Answer in Russian.\n\n{question}",
    }

    def prompt(self, variant: str, question: str) -> str:
        return self.prompts[variant].format(question=question)

    def rate(self, band: str, cfg: dict[str, Any]) -> float:
        return float(cfg["en_rate"])

    def max_tokens(self, variant: str, cfg: dict[str, Any]) -> int:
        return int(cfg["max_tokens"])

    def accept(self, variant: str, completion: str, gold: str) -> bool:
        return correct(completion, gold) and detect_language(completion) == variant


SETUPS: dict[str, FormatSetup | LanguageSetup] = {
    "format": FormatSetup(),
    "language": LanguageSetup(),
}


def get_setup(name: str) -> FormatSetup | LanguageSetup:
    try:
        return SETUPS[name]
    except KeyError as exc:
        known = ", ".join(sorted(SETUPS))
        raise SystemExit(f"unknown setup {name!r}, expected one of: {known}") from exc
