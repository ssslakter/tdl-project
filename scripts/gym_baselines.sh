#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

split="${1:-validation}"
config="${GYM_CONFIG:-configs/reasoning-gym.toml}"
batch_size="${GYM_BATCH_SIZE:-8}"

uv run tdl-gym --config "$config" prepare
uv run tdl-gym --config "$config" eval --model deepseek --split "$split"
uv run tdl-gym --config "$config" eval --model Qwen/Qwen3.5-0.8B --split "$split" --batch-size "$batch_size" --name "Qwen-Qwen3.5-0.8B-batch-$batch_size"
uv run tdl-gym --config "$config" eval --model Qwen/Qwen3.5-9B --split "$split" --batch-size "$batch_size" --name "Qwen-Qwen3.5-9B-batch-$batch_size"
uv run tdl-gym --config "$config" summary
