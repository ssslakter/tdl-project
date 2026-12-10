#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

config="${GYM_CONFIG:-configs/reasoning-gym.toml}"
max_length="${GYM_MAX_LENGTH:-2048}"

uv run tdl-gym --config "$config" trajectories
uv run tdl-gym --config "$config" assemble --max-length "$max_length"
