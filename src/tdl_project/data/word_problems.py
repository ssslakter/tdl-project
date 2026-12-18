import argparse
import hashlib
import json
import random
import re
import time
import tomllib
import urllib.error
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from decimal import Decimal
from pathlib import Path
from typing import Any, Callable

from tqdm import tqdm

from tdl_project.config import ROOT, load_config, repo_path
from tdl_project.data.client import complete
from tdl_project.data.io import download, read_jsonl, write_jsonl
from tdl_project.data.metrics import detect_language, visible_answer

_FINAL = re.compile(r"^####[ \t]*([+-]?\d[\d,]*(?:\.\d+)?)[ \t]*$", re.MULTILINE)
_CONTROL = {"bare": "", "en": "Answer in English.\n\n", "ru": "Answer in Russian.\n\n"}


def fingerprint(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def dataset_manifest(cfg: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "source_url", "source_sha256", "seed", "n_train", "n_validation", "n_test",
        "n_train_templates", "n_validation_templates", "n_test_templates",
    )
    return {"dataset": "GSM-Symbolic-P2", "split_method": "disjoint_original_templates", "config": {key: cfg[key] for key in keys}}


def save_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def cache_rows(path: Path, manifest: dict[str, Any]) -> dict[str, dict[str, Any]]:
    manifest_path = path.with_suffix(".manifest.json")
    if manifest_path.exists():
        if json.loads(manifest_path.read_text()) != manifest:
            raise ValueError(f"settings changed for {path}; use a new output directory or --name")
    elif path.exists():
        raise ValueError(f"missing manifest for existing {path}")
    else:
        save_json(manifest_path, manifest)

    rows = {str(row["id"]): row for row in read_jsonl(path)}
    temporary = path.with_suffix(".tmp")
    write_jsonl(temporary, list(rows.values()))
    temporary.replace(path)
    return rows


def append_row(handle: Any, row: dict[str, Any]) -> None:
    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    handle.flush()


def prepare(cfg: dict[str, Any], folder: Path) -> None:
    manifest = dataset_manifest(cfg)
    manifest_path = folder / "dataset.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise ValueError("dataset settings changed; set a new output_dir in the config")
    if not manifest_path.exists() and folder.exists() and any(folder.iterdir()):
        raise ValueError(f"refusing to overwrite an existing dataset at {folder}")
    source_path = repo_path(str(cfg["source_path"]))
    if not source_path.exists():
        download(str(cfg["source_url"]), source_path)
    if hashlib.sha256(source_path.read_bytes()).hexdigest() != cfg["source_sha256"]:
        raise ValueError(f"source checksum mismatch: {source_path}")

    groups: dict[int, list[dict[str, Any]]] = defaultdict(list)
    questions: set[str] = set()
    source_ids: set[tuple[int, int]] = set()
    for row in read_jsonl(source_path):
        question = str(row["question"]).strip()
        source_id = (int(row["id"]), int(row["instance"]))
        if question in questions or source_id in source_ids:
            raise ValueError(f"duplicate source problem: {source_id}")
        if len(re.findall(r"[A-Za-z]+", question)) < 15:
            raise ValueError(f"source problem is not a natural-language question: {source_id}")
        matches = list(_FINAL.finditer(str(row["answer"])))
        if len(matches) != 1:
            raise ValueError(f"expected one numeric reference answer: {source_id}")
        questions.add(question)
        source_ids.add(source_id)
        groups[int(row["original_id"])].append({
            "source_id": f"p2:{source_id[0]}:{source_id[1]}", "band": "p2",
            "template_id": int(row["original_id"]), "instance": source_id[1],
            "question": question, "gold": matches[0].group(1).replace(",", ""),
        })

    splits = ("train", "validation", "test")
    required_templates = sum(int(cfg[f"n_{split}_templates"]) for split in splits)
    if required_templates > len(groups):
        raise ValueError(f"need {required_templates} templates, source has {len(groups)}")
    template_ids = sorted(groups)
    random.Random(int(cfg["seed"])).shuffle(template_ids)
    datasets: dict[str, list[dict[str, Any]]] = {}
    offset = 0
    for split in splits:
        count = int(cfg[f"n_{split}"])
        template_count = int(cfg[f"n_{split}_templates"])
        if count < 1 or template_count < 1 or count % template_count:
            raise ValueError(f"n_{split} must be positive and divisible by n_{split}_templates")
        per_template = count // template_count
        if split == "train" and per_template % 2:
            raise ValueError("training examples per template must be even for balanced en/ru assignment")
        rows: list[dict[str, Any]] = []
        for template_id in template_ids[offset : offset + template_count]:
            pool = sorted(groups[template_id], key=lambda row: row["source_id"])
            if len(pool) < per_template:
                raise ValueError(f"template {template_id} has {len(pool)} problems; need {per_template}")
            random.Random(f"{cfg['seed']}:{template_id}").shuffle(pool)
            rows.extend({**row, "id": f"{split}:{row['source_id']}"} for row in pool[:per_template])
        offset += template_count
        random.Random(f"{cfg['seed']}:{split}").shuffle(rows)
        datasets[split] = rows
        path = folder / f"{split}.jsonl"
        if path.exists() and fingerprint(read_jsonl(path)) != fingerprint(rows):
            raise ValueError(f"existing dataset differs: {path}")

    save_json(manifest_path, manifest)
    for split, rows in datasets.items():
        path = folder / f"{split}.jsonl"
        write_jsonl(path, rows)
        print(f"{split}: {len(rows)} word problems, {len({r['template_id'] for r in rows})} templates -> {path}")

    preview = "# GSM-Symbolic-P2 examples\n\n" + "\n\n".join(
        f"## {split}\n\n{rows[0]['question']}\n\nReference answer: {rows[0]['gold']}"
        for split, rows in datasets.items()
    )
    (folder / "preview.md").write_text(preview + "\n", encoding="utf-8")


def solve_prompt(question: str, mode: str = "bare") -> str:
    return (
        _CONTROL[mode] + question + "\n\nExplain the solution in a few concise steps, "
        "including what the quantities represent. End with the final numeric answer "
        "on its own line as #### <number>, using a decimal point when needed and no units."
    )


def score(text: str, gold: str) -> dict[str, Any]:
    body = visible_answer(text)
    matches = list(_FINAL.finditer(body))
    answer = matches[-1].group(1).replace(",", "") if matches else None
    correct = answer is not None and Decimal(answer) == Decimal(gold)
    return {"completion": body, "answer": answer, "correct": correct, "language": detect_language(body)}


def request_teacher(prompt: str, api: dict[str, Any], max_tokens: int, temperature: float = 0.0) -> str:
    for attempt in range(int(api["retries"])):
        try:
            return complete(
                base_url=str(api["base_url"]), api_key=str(api["api_key"]), model=str(api["model"]),
                prompt=prompt, max_tokens=max_tokens, temperature=temperature, timeout=int(api["timeout"]),
            )
        except (urllib.error.URLError, TimeoutError, RuntimeError, json.JSONDecodeError, KeyError):
            if attempt + 1 == int(api["retries"]):
                raise
            time.sleep(min(2 ** attempt, 8))
    raise ValueError("API retries must be positive")


def parallel_rows(
    jobs: list[dict[str, Any]], worker: Callable[[dict[str, Any]], dict[str, Any]],
    workers: int, path: Path, saved: dict[str, dict[str, Any]],
) -> None:
    with path.open("a", encoding="utf-8") as handle, ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(worker, job): job for job in jobs}
        for future in tqdm(as_completed(futures), total=len(futures)):
            job = futures[future]
            try:
                result = future.result()
            except Exception as exc:
                result = {**job, "error": f"{type(exc).__name__}: {exc}", "correct": False}
            append_row(handle, result)
            saved[str(result["id"])] = result


def evaluate(args: argparse.Namespace, cfg: dict[str, Any], folder: Path) -> None:
    problems = read_jsonl(folder / f"{args.split}.jsonl")
    if not problems:
        raise ValueError("no problems; run prepare first")
    api = load_config()["openai"]
    teacher = args.model == "deepseek"
    if teacher and args.adapter:
        raise ValueError("--adapter is only supported for local models")
    name = args.name or (str(api["model"]) if teacher else args.adapter or args.model)
    name = re.sub(r"[^A-Za-z0-9._-]+", "-", name).strip(".-") or "model"
    max_tokens = args.max_new_tokens or int(cfg["max_new_tokens"])
    manifest = {
        "dataset": fingerprint(problems), "model": str(api["model"]) if teacher else args.model,
        "adapter": args.adapter, "backend": "openai" if teacher else "transformers",
        "base_url": api["base_url"] if teacher else None, "quantization": args.quantization if not teacher else None,
        "max_new_tokens": max_tokens, "batch_size": args.batch_size if not teacher else None,
        "temperature": 0.0, "enable_thinking": None if teacher else False, "seed": None if teacher else 0,
        "prompt": solve_prompt("{question}"), "controls": _CONTROL,
    }
    out = folder / "eval" / args.split / name
    path = out / "generations.jsonl"
    saved = cache_rows(path, manifest)
    jobs = [
        {**problem, "id": f"{problem['id']}:{mode}", "mode": mode, "prompt": solve_prompt(problem["question"], mode)}
        for problem in problems for mode in _CONTROL
    ]
    pending = [job for job in jobs if job["id"] not in saved or "error" in saved[job["id"]]]
    if teacher:
        def one(job: dict[str, Any]) -> dict[str, Any]:
            text = request_teacher(job["prompt"], api, max_tokens)
            return {**job, **score(text, job["gold"])}

        parallel_rows(pending, one, int(api["workers"]), path, saved)
    elif pending:
        import torch

        from tdl_project.data.eval import generate_texts, load_student

        torch.manual_seed(0)
        model, tokenizer = load_student(args.model, args.adapter, args.quantization)
        with path.open("a", encoding="utf-8") as handle:
            for start in tqdm(range(0, len(jobs), args.batch_size)):
                chunk = jobs[start : start + args.batch_size]
                if all(job["id"] in saved and "error" not in saved[job["id"]] for job in chunk):
                    continue
                texts = generate_texts(model, tokenizer, [job["prompt"] for job in chunk], max_tokens, False)
                for job, text in zip(chunk, texts, strict=True):
                    result = {**job, **score(text, job["gold"])}
                    append_row(handle, result)
                    saved[job["id"]] = result

    rows = [saved[job["id"]] for job in jobs]
    metrics = {"settings": manifest, "groups": []}
    for mode in _CONTROL:
        for band in ("all", *sorted({r["band"] for r in rows})):
            selected = [r for r in rows if r["mode"] == mode and (band == "all" or r["band"] == band)]
            count = len(selected)
            correct = sum(bool(r["correct"]) for r in selected)
            errors = sum("error" in r for r in selected)
            group = {
                "mode": mode, "band": band, "n": count, "correct": correct, "errors": errors,
                "accuracy": correct / count, "missing_final": sum(not r.get("answer") and "error" not in r for r in selected),
                "language": dict(Counter(r.get("language", "unknown") for r in selected)),
            }
            metrics["groups"].append(group)
            print(f"{name} {mode} {band}: {correct}/{count} = {correct / count:.1%}, errors={errors}, language={group['language']}")
    save_json(out / "metrics.json", metrics)
    if any("error" in row for row in rows):
        raise RuntimeError(f"API failures recorded in {path}; rerun the same command to retry them")


def trajectories(cfg: dict[str, Any], folder: Path) -> None:
    problems = read_jsonl(folder / "train.jsonl")
    if not problems:
        raise ValueError("no training problems; run prepare first")
    api = load_config()["openai"]
    max_tokens = int(cfg["trajectory_max_tokens"])
    path = folder / "trajectories.jsonl"
    english_template = solve_prompt("{question}", "en")
    translation_template = (
        "Translate this math word-problem solution into Russian. Preserve the meaning, "
        "every calculation, number, unit, step order, and the final #### line. "
        "Do not solve it again or add steps. "
        "Write only the translated solution.\n\n{solution}"
    )
    saved = cache_rows(path, {
        "dataset": fingerprint(problems), "model": api["model"], "base_url": api["base_url"],
        "max_tokens": max_tokens, "attempts": api["retries"],
        "english_prompt": english_template, "translation_prompt": translation_template,
    })

    def one(problem: dict[str, Any]) -> dict[str, Any]:
        pair: dict[str, Any] = dict(problem)
        attempts: list[dict[str, Any]] = []
        for language in ("en", "ru"):
            prompt = solve_prompt(problem["question"], "en") if language == "en" else translation_template.format(solution=pair["en"])
            for attempt in range(int(api["retries"])):
                text = request_teacher(prompt, api, max_tokens, 0.0 if attempt == 0 else 0.6)
                result = score(text, problem["gold"])
                numbers_match = language == "en" or re.findall(r"\d+", result["completion"]) == re.findall(r"\d+", pair["en"])
                accepted = result["correct"] and result["language"] == language and numbers_match
                attempts.append({"language": language, "attempt": attempt + 1, **result, "accepted": accepted})
                if accepted:
                    pair[language] = result["completion"]
                    break
            else:
                return {**pair, "attempts": attempts, "error": f"no accepted {language} trajectory"}
        return {**pair, "attempts": attempts}

    pending = [p for p in problems if p["id"] not in saved or "error" in saved[p["id"]]]
    parallel_rows(pending, one, int(api["workers"]), path, saved)
    accepted = sum("error" not in row for row in saved.values())
    print(f"verified pairs: {accepted}/{len(problems)} -> {path}")
    if accepted != len(problems):
        raise RuntimeError("some pairs failed; rerun trajectories to retry; assemble requires every pair")


def assemble(args: argparse.Namespace, cfg: dict[str, Any], folder: Path) -> None:
    from tdl_project.finetune.data import render_chat
    from tdl_project.finetune.model import load_tokenizer

    problems = read_jsonl(folder / "train.jsonl")
    pairs = {row["id"]: row for row in read_jsonl(folder / "trajectories.jsonl")}
    if not problems or any(p["id"] not in pairs or "error" in pairs[p["id"]] for p in problems):
        raise ValueError("generate verified en/ru trajectories for every training problem first")

    assigned: dict[str, str] = {}
    for template_id in sorted({p["template_id"] for p in problems}):
        ids = sorted(p["id"] for p in problems if p["template_id"] == template_id)
        random.Random(f"{cfg['seed']}:{template_id}:language").shuffle(ids)
        assigned.update({identifier: "en" if index < len(ids) // 2 else "ru" for index, identifier in enumerate(ids)})

    variants: dict[str, list[dict[str, Any]]] = {"en": [], "mixed": []}
    for problem in problems:
        pair = pairs[problem["id"]]
        if pair["question"] != problem["question"] or pair["gold"] != problem["gold"]:
            raise ValueError(f"trajectory does not match training problem {problem['id']}")
        for variant in variants:
            language = "en" if variant == "en" else assigned[problem["id"]]
            result = score(pair[language], problem["gold"])
            if not result["correct"] or result["language"] != language:
                raise ValueError(f"invalid trajectory: {problem['id']} {language}")
            variants[variant].append({
                "id": problem["id"], "band": problem["band"], "template_id": problem["template_id"], "style": language,
                "messages": [
                    {"role": "user", "content": solve_prompt(problem["question"])},
                    {"role": "assistant", "content": pair[language]},
                ],
            })

    for name in args.tokenizers:
        tokenizer = load_tokenizer(name)
        maximum = 0
        for rows in variants.values():
            for row in rows:
                text = render_chat(tokenizer, row["messages"], False, False)
                length = len(tokenizer(text, add_special_tokens=False)["input_ids"])
                maximum = max(maximum, length)
        print(f"{name}: longest training example = {maximum} tokens")
        if maximum > args.max_length:
            raise ValueError(f"training examples exceed --max-length {args.max_length}; increase it to at least {maximum}")

    for variant, rows in variants.items():
        path = folder / f"messages-{variant}.jsonl"
        write_jsonl(path, rows)
        print(f"{variant}: {len(rows)} -> {path}; {dict(Counter((r['band'], r['style']) for r in rows))}")
    save_json(folder / "training.json", {
        "dataset": fingerprint(problems), "trajectories": fingerprint([pairs[p["id"]] for p in problems]),
        "max_length": args.max_length, "tokenizers": args.tokenizers, "seed": cfg["seed"],
    })


def number_correct(row: dict[str, Any]) -> bool:
    if "error" in row:
        return False
    if row.get("answer") is not None:
        return bool(row["correct"])

    last = row["completion"].strip().rsplit("\n", 1)[-1].strip()
    return bool(re.fullmatch(r"[+-]?\d+(?:\.\d+)?", last)) and Decimal(last) == Decimal(row["gold"])


def summary(folder: Path) -> None:
    columns = ["split", "model", "mode", "band", "n", "correct", "accuracy", "errors", "en", "ru", "unknown"]
    columns.extend(["formatted", "number_correct", "number_accuracy"])
    lines = ["\t".join(columns)]
    for path in sorted((folder / "eval").glob("*/*/metrics.json")):
        metrics = json.loads(path.read_text())
        rows = {r["id"]: r for r in read_jsonl(path.with_name("generations.jsonl"))}
        for group in metrics["groups"]:
            values = [path.parent.parent.name, path.parent.name, group["mode"], group["band"], group["n"],
                      group["correct"], f"{group['accuracy']:.4f}", group["errors"]]
            values.extend(group["language"].get(language, 0) for language in ("en", "ru", "unknown"))
            selected = [r for r in rows.values() if r["mode"] == group["mode"]
                        and group["band"] in ("all", r["band"])]
            if len(selected) == group["n"] and selected:
                numeric = sum(map(number_correct, selected))
                values.extend([sum(r.get("answer") is not None for r in selected), numeric, f"{numeric/len(selected):.4f}"])
            else:
                values.extend(["", "", ""])
            lines.append("\t".join(map(str, values)))
    path = folder / "comparison.tsv"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"saved {path}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="GSM-Symbolic-P2 word problems, baseline evaluation, and bilingual SFT trajectories.")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/word-problems.toml")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("prepare")
    evaluation = subparsers.add_parser("eval")
    evaluation.add_argument("--model", required=True, help="deepseek for the configured OpenAI API, or a local/HF Qwen model")
    evaluation.add_argument("--split", choices=("validation", "test"), default="validation")
    evaluation.add_argument("--adapter")
    evaluation.add_argument("--name")
    evaluation.add_argument("--quantization", choices=("bf16", "nf4"), default="bf16")
    evaluation.add_argument("--batch-size", type=int, default=8)
    evaluation.add_argument("--max-new-tokens", type=int)
    subparsers.add_parser("trajectories")
    assembly = subparsers.add_parser("assemble")
    assembly.add_argument("--tokenizers", nargs="+", default=["Qwen/Qwen3.5-0.8B", "Qwen/Qwen3.5-9B"])
    assembly.add_argument("--max-length", type=int, default=2048)
    subparsers.add_parser("summary")
    args = parser.parse_args(argv)
    with args.config.open("rb") as handle:
        cfg = tomllib.load(handle)
    folder = repo_path(str(cfg["output_dir"]))
    try:
        if args.command != "prepare":
            manifest_path = folder / "dataset.json"
            if not manifest_path.exists() or json.loads(manifest_path.read_text()) != dataset_manifest(cfg):
                raise ValueError("dataset is missing or config changed; run prepare with the matching config first")
        if args.command == "prepare":
            prepare(cfg, folder)
        elif args.command == "eval":
            if args.batch_size < 1 or (args.max_new_tokens is not None and args.max_new_tokens < 1):
                raise ValueError("batch size and token budget must be positive")
            evaluate(args, cfg, folder)
        elif args.command == "trajectories":
            trajectories(cfg, folder)
        elif args.command == "assemble":
            assemble(args, cfg, folder)
        else:
            summary(folder)
    except (ValueError, RuntimeError) as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()
