import argparse
import json
import re
from pathlib import Path
from typing import Any

from tqdm import tqdm

from tdl_project.config import load_config, repo_path
from tdl_project.data.gsm8k import held_out, load_split
from tdl_project.data.io import download, read_jsonl, write_jsonl
from tdl_project.data.metrics import format_summary, score_completion, summarize
from tdl_project.data.setups import SETUPS, get_setup

_ALPACA_URL = "https://huggingface.co/datasets/tatsu-lab/alpaca_eval/resolve/main/alpaca_eval.json"
_CONTROL = {
    "en": "Answer in English.\n\n{question}",
    "ru": "Answer in Russian.\n\n{question}",
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a model on one GSM8K setup.")
    parser.add_argument("--setup", required=True, choices=sorted(SETUPS))
    parser.add_argument("--model", required=True, help="Hugging Face model name or local path")
    parser.add_argument("--adapter", help="LoRA adapter directory saved by tdl-finetune")
    parser.add_argument("--quantization", choices=("bf16", "nf4"))
    parser.add_argument("--max-new-tokens", type=int)
    args = parser.parse_args()
    setup = get_setup(args.setup)

    cfg = load_config()
    gsm = cfg["gsm8k"]
    ev = cfg["eval"]
    quantization = args.quantization or str(ev.get("quantization", "bf16"))
    max_new_tokens = args.max_new_tokens or int(ev["max_new_tokens"])
    problems = held_out(load_split("test", repo_path(str(gsm["source_dir"]))), int(gsm["n_eval"]))
    transfer = load_transfer(
        repo_path(str(ev["transfer_cache"])),
        repo_path(str(ev["transfer_source"])),
        int(ev["n_transfer"]),
        int(ev.get("seed", gsm["seed"])),
    )
    jobs = build_jobs(problems, transfer)
    out_dir = repo_path(str(ev["out_dir"])) / setup.name / _slug(args.model, args.adapter)
    generations = out_dir / "generations.jsonl"
    done = {str(row["id"]) for row in read_jsonl(generations)}
    pending = [job for job in jobs if job["id"] not in done]

    print(f"{setup.name} metric={setup.metric} model={args.model}")
    print(f"jobs {len(jobs)}, already saved {len(done)}, left {len(pending)}")
    if pending:
        model, tokenizer = load_student(args.model, args.adapter, quantization)
        generations.parent.mkdir(parents=True, exist_ok=True)
        with generations.open("a", encoding="utf-8") as handle:
            for job in tqdm(pending):
                try:
                    text = generate_text(
                        model,
                        tokenizer,
                        job["prompt"],
                        max_new_tokens,
                        enable_thinking=bool(ev.get("enable_thinking", False)),
                    )
                    row = {**job, **score_completion(text, job.get("gold"))}
                except Exception as exc:
                    row = {
                        **job,
                        "completion": "",
                        "error": str(exc),
                        "correct": None,
                        "language": "unknown",
                        "has_prose": False,
                        "n_paragraphs": 0,
                        "n_prose_paragraphs": 0,
                    }
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                handle.flush()

    rows = read_jsonl(generations)
    metrics = {"setup": setup.name, "model": args.model, "adapter": args.adapter, **summarize(rows)}
    metrics_path = out_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(format_summary(metrics, setup.metric))
    print(f"generations {generations}")
    print(f"metrics {metrics_path}")


def build_jobs(problems: list[dict[str, Any]], transfer: list[dict[str, str]]) -> list[dict[str, Any]]:
    """Bare test questions, the same questions with a language instruction, and general English questions."""
    jobs: list[dict[str, Any]] = []
    for problem in problems:
        jobs.append(_gsm_job(problem, "bare", None, problem["question"]))
        for instruction, template in _CONTROL.items():
            jobs.append(_gsm_job(problem, "control", instruction, template.format(question=problem["question"])))
    for item in transfer:
        jobs.append(
            {
                "id": f"transfer:{item['id']}",
                "split": "transfer",
                "instruction": None,
                "question": item["question"],
                "prompt": item["question"],
                "gold": None,
            }
        )
    return jobs


def load_transfer(cache: Path, source: Path, n: int, seed: int) -> list[dict[str, str]]:
    cached = read_jsonl(cache)
    if len(cached) >= n:
        return cached[:n]
    if not source.exists():
        download(_ALPACA_URL, source)
    raw = json.loads(source.read_text(encoding="utf-8"))
    chosen = choose_transfer(raw, n, seed)
    write_jsonl(cache, chosen)
    return chosen


def choose_transfer(rows: list[dict[str, Any]], n: int, seed: int) -> list[dict[str, str]]:
    """Ordinary AlpacaEval instructions. Prefer helpful_base, which is everyday questions."""
    import random

    helpful = [row for row in rows if row.get("dataset") == "helpful_base" and str(row.get("instruction", "")).strip()]
    pool = helpful if len(helpful) >= n else [row for row in rows if str(row.get("instruction", "")).strip()]
    if len(pool) < n:
        raise RuntimeError(f"need {n} transfer questions, have {len(pool)}")
    picked = random.Random(seed).sample(pool, n)
    picked.sort(key=lambda row: str(row["instruction"]))
    return [{"id": f"alpaca-{index}", "question": str(row["instruction"]).strip()} for index, row in enumerate(picked)]


def load_student(model_name: str, adapter: str | None, quantization: str) -> tuple[Any, Any]:
    import torch
    from transformers import AutoModelForCausalLM

    from tdl_project.finetune.model import load_tokenizer

    if quantization == "nf4" and not torch.cuda.is_available():
        raise RuntimeError("nf4 needs a CUDA GPU")

    tokenizer = load_tokenizer(model_name)
    kwargs: dict[str, Any] = {}
    if quantization == "nf4":
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        kwargs["device_map"] = {"": 0}
    elif torch.cuda.is_available():
        kwargs["dtype"] = torch.bfloat16
        kwargs["device_map"] = {"": 0}
    else:
        kwargs["dtype"] = torch.float32

    model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    model.config.use_cache = True
    return model, tokenizer


def generate_text(model: Any, tokenizer: Any, prompt: str, max_new_tokens: int, enable_thinking: bool) -> str:
    import torch

    from tdl_project.finetune.data import render_chat

    rendered = render_chat(
        tokenizer,
        [{"role": "user", "content": prompt}],
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )
    inputs = tokenizer(rendered, return_tensors="pt")
    device = next(model.parameters()).device
    inputs = {key: value.to(device) for key, value in inputs.items()}
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
    new_tokens = output[0, inputs["input_ids"].shape[1] :]
    return tokenizer.decode(new_tokens, skip_special_tokens=True)


def _gsm_job(problem: dict[str, Any], split: str, instruction: str | None, prompt: str) -> dict[str, Any]:
    suffix = split if instruction is None else f"{split}:{instruction}"
    return {
        "id": f"{problem['id']}:{suffix}",
        "split": split,
        "instruction": instruction,
        "problem_id": problem["id"],
        "band": problem["band"],
        "n_ops": problem["n_ops"],
        "question": problem["question"],
        "prompt": prompt,
        "gold": problem["gold"],
    }


def _slug(model: str, adapter: str | None) -> str:
    name = adapter or model
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", name).strip("-")
    return slug[-80:] or "model"


if __name__ == "__main__":
    main()
