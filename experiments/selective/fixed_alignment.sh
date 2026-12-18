set -eu
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$PWD/src"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
mkdir -p runs/language_grid
exec 8>runs/language_grid/4B.lock
flock -n 8 || exit 1
.venv/bin/python -u experiments/selective/fixed_alignment.py
