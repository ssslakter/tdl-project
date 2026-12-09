import argparse
import json
import urllib.error
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

from tqdm import tqdm

from tdl_project.config import load_config, repo_path
from tdl_project.data.client import complete
from tdl_project.data.gsm8k import bands, difficulty, gold_number, load_split
from tdl_project.data.io import read_jsonl
from tdl_project.data.setups import SETUPS, get_setup

_TEMPERATURE = (0.0, 0.6)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate both variants of a GSM8K setup and keep verified answers.")
    parser.add_argument("--setup", required=True, choices=sorted(SETUPS))
    args = parser.parse_args()
    setup = get_setup(args.setup)

    cfg = load_config()
    openai = cfg["openai"]
    gsm = cfg["gsm8k"]
    spec = cfg["setups"][setup.name]
    base_url = str(openai["base_url"])
    api_key = str(openai["api_key"])
    model = str(openai["model"])
    retries = int(openai["retries"])
    timeout = int(openai["timeout"])
    workers = int(openai["workers"])
    width = int(gsm["candidates_per_band"])

    raw_path = repo_path(str(spec["raw"]))
    train = load_split("train", repo_path(str(gsm["source_dir"])))
    easy, hard = bands(train, width)
    done = {str(row["id"]) for row in read_jsonl(raw_path)}
    todo = [(row, "easy") for row in easy if row["id"] not in done]
    todo += [(row, "hard") for row in hard if row["id"] not in done]

    print(f"{setup.name}: {model} @ {base_url}")
    print(f"candidates {len(easy)} easy + {len(hard)} hard, saved {len(done)}, left {len(todo)}")
    if not todo:
        return

    raw_path.parent.mkdir(parents=True, exist_ok=True)
    wrote = 0
    skipped = 0
    last_error = ""

    def one(row: dict[str, str], band: str) -> tuple[dict[str, Any] | None, str]:
        try:
            gold = gold_number(row["answer"])
            solved, error = _pair(
                setup=setup,
                spec=spec,
                base_url=base_url,
                api_key=api_key,
                model=model,
                question=row["question"],
                gold=gold,
                retries=retries,
                timeout=timeout,
            )
        except Exception as exc:
            return None, str(exc)
        if solved is None:
            return None, error
        return {
            "id": row["id"],
            "band": band,
            "setup": setup.name,
            "model": model,
            "question": row["question"],
            "gold": gold,
            **difficulty(row["answer"]),
            **solved,
            "gsm_answer": row["answer"],
        }, ""

    with raw_path.open("a", encoding="utf-8") as handle, ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(one, row, band) for row, band in todo]
        for future in tqdm(as_completed(futures), total=len(futures)):
            record, error = future.result()
            if record is None:
                skipped += 1
                last_error = error or last_error
                continue
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            wrote += 1

    print(f"saved {wrote}, skipped {skipped}, raw {raw_path}")
    if last_error:
        print(f"last error: {last_error}")


def _pair(
    *,
    setup: Any,
    spec: dict[str, Any],
    base_url: str,
    api_key: str,
    model: str,
    question: str,
    gold: str,
    retries: int,
    timeout: int,
) -> tuple[dict[str, str] | None, str]:
    solved: dict[str, str] = {}
    error = ""
    for variant in setup.variants:
        got: str | None = None
        for attempt in range(retries):
            try:
                text = complete(
                    base_url=base_url,
                    api_key=api_key,
                    model=model,
                    prompt=setup.prompt(variant, question),
                    max_tokens=setup.max_tokens(variant, spec),
                    temperature=_TEMPERATURE[0] if attempt == 0 else _TEMPERATURE[1],
                    timeout=timeout,
                )
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, RuntimeError, KeyError) as exc:
                error = str(exc)
                continue
            if setup.accept(variant, text, gold):
                got = text
                break
            error = f"rejected {variant}"
        if got is None:
            return None, error or f"no {variant} answer"
        solved[variant] = got
    return solved, ""


if __name__ == "__main__":
    main()
