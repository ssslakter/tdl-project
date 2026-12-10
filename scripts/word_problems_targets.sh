#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

config="${WORD_PROBLEMS_CONFIG:-configs/word-problems.toml}"
max_length="${SFT_MAX_LENGTH:-2048}"

uv run tdl-word-problems --config "$config" trajectories
uv run tdl-word-problems --config "$config" assemble --max-length "$max_length"
