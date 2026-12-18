import argparse
from pathlib import Path

from instruction_probe import Engine, evaluate, instruct, load_adapter, read_jsonl


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", choices=("matched", "bank"), default="matched")
    args = parser.parse_args()
    root = args.root

    texts = Path("runs/text")
    rows = [dict(r, domain="clinc") for r in read_jsonl(texts / "clinc/test.jsonl")]
    seen = {
        r["text"]
        for path in ("clinc/validation", "emotion/targets", "bank77/targets")
        for r in read_jsonl(texts / f"{path}.jsonl")
    }
    rows = [r for r in rows if r["text"] not in seen]
    engine = Engine("4B", cap=17)

    for method in ("mixed-0", "k5-1", "rk5-1"):
        for seed in range(3):
            run = f"{method}-{seed}"
            load_adapter(engine, seed, Path("runs") / root / "4B" / run / "step-200")

            for language in ("default", "Russian", "English", "prefix_native"):
                out = Path("runs/domain_test") / root / run / language
                if (out / "metrics.json").exists():
                    continue

                prompts = rows if language == "default" else [instruct(r, language) for r in rows]
                evaluate(engine, prompts, out, 96, dict(batch=96, run=run, request=language, train=root))


if __name__ == "__main__":
    main()
