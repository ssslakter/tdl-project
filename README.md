# TDL Project

Fine-tuning experiments on Qwen3.5. The library builds GSM8K and GSM-Symbolic-P2 data, trains a LoRA-FA adapter, and scores task accuracy and response language. `experiments/selective` runs the same comparison with an empirical NTK projection.

## Install

Python 3.14 or newer, [uv](https://docs.astral.sh/uv/), and a CUDA GPU for local Qwen training and NF4 quantization.

```bash
uv sync --locked
```

Teacher calls go to an OpenAI-compatible endpoint. These variables override `[data.openai]` in `configs/common.toml`:

```bash
export OPENAI_BASE_URL="http://127.0.0.1:8000/v1"
export OPENAI_MODEL="deepseek-ai/DeepSeek-V4.1-Flash-1017"
export OPENAI_API_KEY="EMPTY"
export CUDA_VISIBLE_DEVICES=0
```

`EMPTY` fits a local server that does not check the key. Point `HF_HOME` at a model cache if you do not want the Hugging Face default. Set `HF_HUB_OFFLINE=1` when that cache is already filled.

Run every command from the repository root.

## Library

| Command | What it does |
|---|---|
| `uv run tdl-generate --setup language` | English and Russian GSM8K solutions |
| `uv run tdl-generate --setup format` | Concise and verbose GSM8K solutions |
| `uv run tdl-assemble --setup language` | GSM8K training file. `format` is the other setup |
| `uv run tdl-eval --setup language --model <model>` | GSM8K accuracy, response language, and AlpacaEval language |
| `uv run tdl-word-problems <command>` | GSM-Symbolic-P2 splits, trajectories, training data, scores |
| `uv run tdl-finetune --model <config> --data <messages.jsonl>` | LoRA-FA training |

`tdl-project` calls the same entry point as `tdl-finetune`. Each command prints its flags with `--help`.

GSM8K assembly writes `prompt` and `completion`. `tdl-finetune` reads one chat per line:

```json
{"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}
```

GSM-Symbolic-P2 assembly already uses that schema. The full word-problem sequence is in `docs/word-problems.md`. To start it:

```bash
bash scripts/word_problems_baselines.sh validation
bash scripts/word_problems_targets.sh
uv run tdl-finetune --model qwen3.5-0.8b \
  --data data/gsm-symbolic-p2/v1/messages-mixed.jsonl \
  --output-dir runs/gsm-symbolic-p2/qwen3.5-0.8b-mixed \
  --quantization bf16 --max-length 2048 --learning-rate 5e-4
```

Training loads `configs/common.toml`, then `configs/models/<name>.toml`, then CLI flags. The shared default is NF4. `--quantization bf16` keeps the weights in bfloat16. Only assistant tokens enter the loss. Base weights and LoRA A stay frozen, and AdamW updates B.

## Selective experiments

`experiments/selective/run.sh` puts `src` on `PYTHONPATH` and runs one script on the GPU in `CUDA_VISIBLE_DEVICES` (default `0`).

```bash
bash experiments/selective/run.sh tasks.py
bash experiments/selective/run.sh engine.py
bash experiments/selective/run.sh sweep.py --batch 32
bash experiments/selective/run.sh text_data.py
bash experiments/selective/run.sh text_sweep.py --batch 8
```

Outputs land in `runs/`. Generated datasets land in `data/`. Both are gitignored. Use a fresh output directory when the data, model revision, or protocol changes. A run skips work whose output files are already present.

`instruction_probe.py --methods` chooses which saved runs to score. The default is the full list. `domain_probe.py --root matched` reads `runs/matched`. Pass `--root bank` for the other training set. `bash experiments/selective/matched.sh <lane>` runs one job shard (`0`, `1`, or `2`) of `matched.py`. `bash experiments/selective/language_grid.sh` walks the 9B and 4B grid. Set `SIZES="4B"` to skip 9B.

## Layout

| Path | Contents |
|---|---|
| `src/tdl_project/data/` | Teacher client, dataset build, evaluation |
| `src/tdl_project/finetune/` | Training config, model, loss, loop |
| `src/tdl_project/utils/` | Adapter checkpoint hooks |
| `configs/` | Shared and per-model settings |
| `experiments/selective/` | NTK and transfer runs |
| `scripts/` | GSM-Symbolic-P2 helpers |
| `docs/word-problems.md` | Word-problem protocol |
