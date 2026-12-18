set -eu
lane="${1:?lane 0, 1, or 2}"
case "$lane" in
    0|1|2) ;;
    *) exit 2 ;;
esac
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$PWD/src:$PWD/experiments/selective"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
mkdir -p runs/matched
exec 9>"runs/matched/lane-$lane.lock"
flock -n 9 || exit 1
.venv/bin/python -u experiments/selective/matched.py "$lane" >> "runs/matched/lane-$lane.log" 2>&1
