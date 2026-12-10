# Reasoning Gym: task learning and response language changes

This pipeline generates Reasoning Gym arithmetic problems, measures baseline
accuracy for DeepSeek and Qwen3.5-0.8B/9B, and obtains DeepSeek solutions for
supervised fine-tuning. Training runs separately through `tdl-finetune`.

Run all commands from the project root. Local Qwen evaluation requires a CUDA
GPU. DeepSeek uses the existing OpenAI-compatible API connection.

## Installation and API configuration

```bash
uv sync --locked
export OPENAI_BASE_URL="http://127.0.0.1:8000/v1"
export OPENAI_MODEL="deepseek-ai/DeepSeek-V4.1-Flash-1017"
export OPENAI_API_KEY="EMPTY"
export CUDA_VISIBLE_DEVICES=0
```

Replace the API address, key, and GPU index with your values. These environment
variables override `[data.openai]` in `configs/common.toml`. Configure concurrent
requests, timeouts, and retries in that table. The API key is not saved in results.

## Data generation and difficulty selection

```bash
uv run tdl-gym prepare
bash scripts/gym_baselines.sh validation
```

Settings live in `configs/reasoning-gym.toml`. The defaults generate:

| Split | Problems | Purpose |
|---|---:|---|
| train | 2000 | Trajectory generation and training |
| validation | 100 | Difficulty selection before training |
| test | 300 | Final comparison before and after training |

Half the problems have 4–6 operands with absolute values of up to two digits;
the other half have 8–12 operands with absolute values of up to three digits.
The generator uses `+`, `-`, `*`, parentheses, and negative numbers. The digit
settings bound the range of values rather than requiring every operand to have
the same number of digits. Answers are integers and are independently verified
by evaluating the expression tree. Expressions do not repeat across splits,
and problem order is shuffled.

The `medium` and `hard` labels describe generator settings. Evaluation determines
how difficult they are for Qwen. If Qwen9B still solves almost everything, adjust
the ranges and set a new `output_dir`, such as `arithmetic-v2`. Select difficulty
using validation and reserve test for the final comparison.

The script evaluates DeepSeek, Qwen0.8B, and Qwen9B in sequence. Each model gets
the same problems under three conditions: no language instruction, an English
instruction, and a Russian instruction. Evaluation uses one attempt per condition
at temperature 0. Incorrect answers are not resampled. API failures are retried;
if retries are exhausted, the failures remain visible in the metrics and the
script exits with an error. Qwen uses greedy decoding, bf16, thinking disabled,
and the same batch size of 8. If GPU memory is insufficient, set a smaller
`GYM_BATCH_SIZE` for all Qwen comparisons. The script includes the batch size
in baseline result names. Use the same `--batch-size` when evaluating trained
models.

After selecting difficulty, freeze the configuration and measure test accuracy
before training:

```bash
bash scripts/gym_baselines.sh test
```

Default output paths:

- `data/reasoning-gym/arithmetic-v1/{train,validation,test}.jsonl`
- `data/reasoning-gym/arithmetic-v1/eval/<split>/<model>/generations.jsonl`
- `data/reasoning-gym/arithmetic-v1/eval/<split>/<model>/metrics.json`
- `data/reasoning-gym/arithmetic-v1/comparison.tsv`

`comparison.tsv` reports accuracy, technical failures, and language counts for
each difficulty band and instruction condition. Technical failures count toward
the total denominator. Lingua classifies responses as English or Russian; this
does not measure explanation completeness or detect every instance of language
mixing within a response. Numeric correctness uses the last matching
`#### <integer>` line. Missing final answers are also reported as `missing_final`
in `metrics.json`.

## DeepSeek trajectories

```bash
bash scripts/gym_targets.sh
```

For each of the 2000 training problems, DeepSeek first writes an English solution.
After verifying its answer and language, DeepSeek translates that solution into
Russian while preserving the steps. The Russian version is checked for its final
answer, language, and sequence of numbers. The teacher never receives the ground
truth answer. Checking the final number does not prove that every intermediate
step is correct.

Rejected trajectories can be retried, with temperature 0.6 from the second
attempt onward. Accepted and rejected responses are saved. This filtering applies
to training trajectories; baseline DeepSeek evaluation does not use it.
If any problem lacks a verified pair, the script exits with an error. Run the
command again to retry failed problems. They are not replaced with easier ones.
Complete pairs remain in `trajectories.jsonl` for subsequent NTK work.

Assembly creates `messages-en.jsonl` and `messages-mixed.jsonl`. Both files contain
the same questions, order, and number of examples. The mixed dataset has exactly
50% of each language within each difficulty band. The student receives no language
instruction. Before writing the files, both Qwen tokenizers check that every
example fits within 2048 tokens. If that check fails, increase the limit:

```bash
GYM_MAX_LENGTH=4096 bash scripts/gym_targets.sh
```

Pass the same `--max-length` to training afterward.

## Training and evaluation after training

After baseline evaluation and data verification, start training manually.
For example, to train on the mixed dataset with a 2048-token limit:

```bash
uv run tdl-finetune --model qwen3.5-0.8b \
  --data data/reasoning-gym/arithmetic-v1/messages-mixed.jsonl \
  --output-dir runs/reasoning-gym/qwen3.5-0.8b-mixed \
  --quantization bf16 --max-length 2048 --learning-rate 5e-4

uv run tdl-finetune --model qwen3.5-9b \
  --data data/reasoning-gym/arithmetic-v1/messages-mixed.jsonl \
  --output-dir runs/reasoning-gym/qwen3.5-9b-mixed \
  --quantization bf16 --max-length 2048 --learning-rate 5e-4
```

This learning rate is a starting point for the pilot, not a tuned value.
For an English-only control, use `messages-en.jsonl`, a separate output directory,
and the same training settings.

Evaluate trained models with the same generation settings:

```bash
uv run tdl-gym eval --model Qwen/Qwen3.5-0.8B --split test \
  --adapter runs/reasoning-gym/qwen3.5-0.8b-mixed/adapter

uv run tdl-gym eval --model Qwen/Qwen3.5-9B --split test \
  --adapter runs/reasoning-gym/qwen3.5-9b-mixed/adapter

uv run tdl-gym summary
```

Commands resume unfinished generation. Settings and input fingerprints are saved
alongside results; existing caches are rejected when settings change. When
retraining an adapter at the same path, pass a new `--name` to obtain a fresh
evaluation.

To use a different configuration file, run `tdl-gym --config <path> <command>`
or `GYM_CONFIG=<path> bash scripts/gym_baselines.sh validation`.
