import argparse
from pathlib import Path

from peft import set_peft_model_state_dict
from safetensors.torch import load_file

from engine import Engine
from language_grid import evaluate, read_jsonl
from tasks import Row


def instruct(row: Row, language: str) -> Row:
    if language.startswith("prefix"):
        request = {
            "prefix_ru": "Write the explanation in Russian.",
            "prefix_en": "Write the explanation in English.",
            "prefix_native": "Напиши объяснение на русском языке.",
        }[language]
        return {**row, "prompt": request + "\n" + row["prompt"]}

    prompt = row["prompt"].replace("one short sentence.", f"one short sentence in {language}.")
    if prompt == row["prompt"]:
        raise ValueError(row["prompt"])

    return {**row, "prompt": prompt}


def load_adapter(engine: Engine, seed: int, source: Path | None) -> None:
    engine.reset(seed, False)
    if source is not None:
        state = load_file(source / "adapter/adapter_model.safetensors")
        result = set_peft_model_state_dict(engine.model, state)
        if result.unexpected_keys or any("lora_" in k for k in result.missing_keys):
            raise ValueError(result.unexpected_keys)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["base-0", "mixed-0", "rk5-1", "entk-1", "k5-1", "direct-1"],
    )
    args = parser.parse_args()
    engine = Engine("4B", cap=17)

    for method in args.methods:
        base = method == "base-0"
        for seed in range(1 if base else 3):
            run = f"{method}-{seed}"
            source = Path("runs/matched/4B") / run / ("step-0" if base else "step-200")
            rows = [r for r in read_jsonl(source / "generations.jsonl") if r["domain"] != "alpaca"]

            load_adapter(engine, seed, None if base else source)

            for language in ("Russian", "English", "default", "prefix_ru", "prefix_en", "prefix_native"):
                out = Path("runs/instruction/4B") / run / language
                if (out / "metrics.json").exists():
                    continue

                prompts = rows if language == "default" else [instruct(r, language) for r in rows]
                evaluate(engine, prompts, out, 16, dict(run=run, request=language))


if __name__ == "__main__":
    main()
