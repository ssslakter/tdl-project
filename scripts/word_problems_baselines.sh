#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

split="${1:-validation}"
config="${WORD_PROBLEMS_CONFIG:-configs/word-problems.toml}"
batch_size="${EVAL_BATCH_SIZE:-8}"

uv run tdl-word-problems --config "$config" prepare

status=0
uv run tdl-word-problems --config "$config" eval --model deepseek --split "$split" || status=1
uv run tdl-word-problems --config "$config" eval --model Qwen/Qwen3.5-0.8B --split "$split" --batch-size "$batch_size" --name "Qwen-Qwen3.5-0.8B-batch-$batch_size" || status=1
uv run tdl-word-problems --config "$config" eval --model Qwen/Qwen3.5-9B --split "$split" --batch-size "$batch_size" --name "Qwen-Qwen3.5-9B-batch-$batch_size" || status=1
uv run tdl-word-problems --config "$config" summary

if (( status != 0 )); then
    printf '%s\n' 'Some evaluations failed. Available results were summarized; inspect their metrics and logs.' >&2
fi

exit "$status"
