set -eu
gpu="${1:-${CUDA_VISIBLE_DEVICES:-0}}"
export CUDA_VISIBLE_DEVICES="$gpu"
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$PWD/src"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
root=runs/language_grid
mkdir -p "$root"
exec 9>"$root/queue.lock"
flock -n 9 || exit 1

sizes="${SIZES:-9B 4B}"

run_phase() {
    size=$1
    phase=$2
    seed=$3
    if [ "$size" = 9B ]; then threshold=28672; micro=4; else threshold=19456; micro=8; fi
    log="$root/$size-$phase-$seed.log"
    if grep -q '^phase complete' "$log" 2>/dev/null; then return; fi
    while [ "$micro" -ge 1 ]; do
        while [ "$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits)" -lt "$threshold" ]; do
            echo "$(date -Is) waiting for $threshold MiB on GPU $gpu"
            sleep 60
        done
        echo "$(date -Is) $size $phase seed $seed micro $micro"
        if .venv/bin/python -u experiments/selective/language_grid.py "$size" "$phase" "$seed" --micro "$micro" >> "$log" 2>&1; then return; fi
        tail -n 8 "$log"
        tail -n 8 "$log" | grep -qi 'out of memory' || return 1
        micro=$((micro / 2))
    done
    return 1
}

for seed in 0 1 2; do
    for phase in core grid variants; do
        for size in $sizes; do
            run_phase "$size" "$phase" "$seed"
        done
    done
done
echo "language grid complete"
