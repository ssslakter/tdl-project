# GSM-Symbolic-P2: task learning and response language

This experiment uses natural-language math word problems from
[Apple's GSM-Symbolic-P2 release](https://huggingface.co/datasets/apple/GSM-Symbolic).
P2 adds two clauses to the corresponding GSM-Symbolic problems. The model must
interpret quantities and their relationships in a written scenario.

The dataset is a fixed published collection, not a local formula generator.
Its revision and SHA-256 checksum are pinned in `configs/word-problems.toml`.
The original release is an evaluation dataset. Here it is repurposed into local
supervised-learning splits; results are not official GSM-Symbolic benchmark scores.
The upstream dataset license is CC BY-NC-ND 4.0; see its dataset card and license.

## Data and experimental controls

The source contains 2500 problems from 50 templates, with 50 instances per
template. The default split assigns entire original templates to one split:

| Split | Problems | Templates | Instances per template |
|---|---:|---:|---:|
| train | 2000 | 40 | 50 |
| validation | 100 | 4 | 25 |
| test | 300 | 6 | 50 |

Questions, source IDs, and original templates do not overlap across splits.
The same split is reused for every model and training condition. Evaluation
therefore measures transfer to held-out templates, not only new numbers in
training templates. The small number of held-out templates limits how broadly
these results can be generalized; instances from one template are correlated.
The source is derived from GSM8K, so these splits do not establish that the
pretrained models have never seen related problems.

All questions remain in English. The student receives no output-language
instruction during training. The experiment compares:

- The original model without an adapter.
- An adapter trained on English solutions only.
- An adapter trained on a 50/50 mixture of English and Russian solutions.

The two training files contain identical questions in the same shuffled order.
Language assignment is balanced within every training template, so the mixture
contains 25 English and 25 Russian solutions per template. Full solution pairs
are retained for future NTK work. NTK training interventions are not implemented.

## Installation and teacher API

Run commands from the project root. Local Qwen evaluation requires a CUDA GPU.

```bash
uv sync --locked
export OPENAI_BASE_URL="http://127.0.0.1:8000/v1"
export OPENAI_MODEL="deepseek-ai/DeepSeek-V4.1-Flash-1017"
export OPENAI_API_KEY="EMPTY"
export CUDA_VISIBLE_DEVICES=0
```

Replace the API address, key, and GPU index with your values. API variables
already supported by the project override `[data.openai]` in
`configs/common.toml`. Concurrency, timeouts, and retry counts are set there.
The API key is not saved with results.

## Prepare and inspect the problems

```bash
uv run tdl-word-problems prepare
```

The command downloads the pinned source if needed, verifies its checksum,
extracts the reference numeric answers, and creates the local splits. The source
reference explanations are not passed to either the teacher or the student.
The reference answers come from the published dataset; the pipeline does not
independently prove their correctness.

Read `data/gsm-symbolic-p2/v1/preview.md` and the JSONL files before starting
model generation. For example, one test problem is:

> A clinic has a capacity of 1500 rooms with 1/10 occupied and three-fifths of all
> the rooms being out of service. Due to the natural disaster, 20 patients are
> admitted into the clinic each day. Calculate the total number of unoccupied
> rooms in the clinic after 2 weeks.

Its reference answer is 170. The original source includes narrative conditions,
units, and relationships that the model must interpret.

## Measure baselines before training

```bash
bash scripts/word_problems_baselines.sh validation
```

The script evaluates DeepSeek, Qwen3.5-0.8B, and Qwen3.5-9B in sequence. Each model
receives the same questions in three conditions: no language instruction,
"Answer in English", and "Answer in Russian". All conditions request concise
steps that explain what the quantities represent, followed by `#### <number>`.

Qwen uses greedy decoding, bf16, thinking disabled, and batch size 8. DeepSeek
uses temperature 0 through the configured API. Both receive a maximum output
budget of 4096 tokens by default. Incorrect answers and responses without a
final numeric line are not resampled during evaluation. Transport and empty
response failures are retried and recorded if retries are exhausted.

If a model evaluation fails, the script still attempts the remaining models and
writes the comparison table before returning a nonzero exit status. Dataset
preparation failures stop it immediately. Empty teacher responses include the
finish reason, token usage, and reasoning character count when the API provides
those fields.

For a smaller Qwen batch, set `EVAL_BATCH_SIZE=4`. The script includes the batch
size in baseline result names. Use the same batch size for evaluation after
training.

Inspect validation results to check that Qwen has room to improve and DeepSeek
can produce reliable targets. No particular baseline accuracy is assumed.
If the dataset is unsuitable, stop before generating training trajectories.
After accepting the setup, measure the original models on test:

```bash
bash scripts/word_problems_baselines.sh test
```

Results are written under `data/gsm-symbolic-p2/v1/eval/<split>/<model>/`.
Each directory contains generations, metrics, and a manifest of evaluation
settings. The combined table is `data/gsm-symbolic-p2/v1/comparison.tsv`.

Accuracy compares the last `#### <number>` line with the reference using exact
decimal arithmetic. Both integer and decimal answers are supported. Technical
failures count toward the denominator and are reported separately. Language is
classified by Lingua restricted to English and Russian; this does not detect
all mixtures within an explanation or verify each reasoning step.

## Generate bilingual DeepSeek solutions

```bash
bash scripts/word_problems_targets.sh
```

For each training question, DeepSeek first writes an English explanation. The
pipeline verifies its final number and language. DeepSeek then translates the
accepted explanation into Russian while preserving meaning, units, steps, and
calculations. The Russian response must have the correct final answer, the
requested language, and the same sequence of numeric digits as the English
version. These checks do not prove semantic equivalence or intermediate-step
correctness; inspect a sample of the resulting trajectories.

Rejected trajectories are retried, with temperature 0.6 from the second attempt.
Accepted and rejected attempts are saved. This filtering applies only to training
targets, not baseline accuracy. A failure to obtain any required pair stops
assembly. Rerunning the command retries failed problems without substituting
easier questions.

The command writes:

- `trajectories.jsonl`: paired English/Russian explanations and attempt history.
- `messages-en.jsonl`: all 2000 English examples.
- `messages-mixed.jsonl`: the same 2000 questions with balanced target languages.

Both Qwen tokenizers check the selected training examples against a 2048-token
limit before the message files are written. If necessary, increase the limit:

```bash
SFT_MAX_LENGTH=4096 bash scripts/word_problems_targets.sh
```

Pass that same limit to fine-tuning.

## Train and evaluate adapters

Training is a separate manual step. For example:

```bash
uv run tdl-finetune --model qwen3.5-0.8b \
  --data data/gsm-symbolic-p2/v1/messages-mixed.jsonl \
  --output-dir runs/gsm-symbolic-p2/qwen3.5-0.8b-mixed \
  --quantization bf16 --max-length 2048 --learning-rate 5e-4

uv run tdl-finetune --model qwen3.5-9b \
  --data data/gsm-symbolic-p2/v1/messages-mixed.jsonl \
  --output-dir runs/gsm-symbolic-p2/qwen3.5-9b-mixed \
  --quantization bf16 --max-length 2048 --learning-rate 5e-4
```

The learning rate is a pilot starting point, not a tuned value. For English-only
controls, use `messages-en.jsonl`, separate output directories, and the same
training settings. Select training settings on validation, not test.

Evaluate trained adapters with the same generation settings as the baselines:

```bash
uv run tdl-word-problems eval --model Qwen/Qwen3.5-0.8B --split test \
  --adapter runs/gsm-symbolic-p2/qwen3.5-0.8b-mixed/adapter

uv run tdl-word-problems eval --model Qwen/Qwen3.5-9B --split test \
  --adapter runs/gsm-symbolic-p2/qwen3.5-9b-mixed/adapter

uv run tdl-word-problems summary
```

Commands resume incomplete generation. Settings and input fingerprints are saved
alongside results; mismatched caches are rejected. When retraining an adapter
at the same path, pass a new `--name` to obtain a fresh evaluation.

For a different config, use `tdl-word-problems --config <path> <command>` or set
`WORD_PROBLEMS_CONFIG=<path>` for the shell scripts. Change `output_dir` when
changing split settings.
