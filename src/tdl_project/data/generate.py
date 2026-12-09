import json
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

from tqdm import tqdm

from tdl_project.config import load_config, repo_path
from tdl_project.data.gsm8k import (
    PROMPTS,
    bands,
    correct,
    difficulty,
    gold_number,
    load_split,
    read_jsonl,
)

_TEMPERATURE = (0.0, 0.6)


def main() -> None:
    cfg = load_config()
    openai = cfg["openai"]
    gsm = cfg["gsm8k"]
    base_url = str(openai["base_url"])
    api_key = str(openai["api_key"])
    model = str(openai["model"])
    retries = int(openai["retries"])
    timeout = int(openai["timeout"])
    workers = int(openai["workers"])
    max_tokens = {
        "concise": int(openai["concise_max_tokens"]),
        "verbose": int(openai["verbose_max_tokens"]),
    }
    width = int(gsm["candidates_per_band"])

    raw_path = repo_path(str(gsm["raw"]))
    train = load_split("train", repo_path(str(gsm["source_dir"])))
    easy, hard = bands(train, width)
    done = {str(row["id"]) for row in read_jsonl(raw_path)}
    todo = [(row, "easy") for row in easy if row["id"] not in done]
    todo += [(row, "hard") for row in hard if row["id"] not in done]

    print(f"{model} @ {base_url}")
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
                base_url=base_url,
                api_key=api_key,
                model=model,
                question=row["question"],
                gold=gold,
                retries=retries,
                timeout=timeout,
                max_tokens=max_tokens,
            )
        except Exception as exc:
            return None, str(exc)
        if solved is None:
            return None, error
        return {
            "id": row["id"],
            "band": band,
            "model": model,
            "question": row["question"],
            "gold": gold,
            **difficulty(row["answer"]),
            "concise": solved["concise"],
            "verbose": solved["verbose"],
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


def chat_url(base_url: str) -> str:
    base = base_url.rstrip("/")
    suffix = "/chat/completions"
    if base.endswith(suffix):
        return base
    return base + suffix


def _pair(
    *,
    base_url: str,
    api_key: str,
    model: str,
    question: str,
    gold: str,
    retries: int,
    timeout: int,
    max_tokens: dict[str, int],
) -> tuple[dict[str, str] | None, str]:
    solved: dict[str, str] = {}
    error = ""
    for style in ("concise", "verbose"):
        got: str | None = None
        for attempt in range(retries):
            try:
                text = _complete(
                    base_url=base_url,
                    api_key=api_key,
                    model=model,
                    prompt=PROMPTS[style].format(question=question),
                    max_tokens=max_tokens[style],
                    temperature=_TEMPERATURE[0] if attempt == 0 else _TEMPERATURE[1],
                    timeout=timeout,
                )
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, RuntimeError, KeyError) as exc:
                error = str(exc)
                continue
            if correct(text, gold):
                got = text
                break
            error = f"rejected {style}"
        if got is None:
            return None, error or f"no {style} answer"
        solved[style] = got
    return solved, ""


def _complete(
    *,
    base_url: str,
    api_key: str,
    model: str,
    prompt: str,
    max_tokens: int,
    temperature: float,
    timeout: int,
) -> str:
    body = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
    ).encode()
    request = urllib.request.Request(
        chat_url(base_url),
        data=body,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.load(response)
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:400]
        raise RuntimeError(f"HTTP {exc.code}: {detail}") from exc

    content = payload["choices"][0]["message"].get("content")
    if not isinstance(content, str) or not content.strip():
        raise RuntimeError("empty completion")
    return content.strip()


if __name__ == "__main__":
    main()
