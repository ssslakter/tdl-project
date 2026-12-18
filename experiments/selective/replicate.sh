set -eu
gpu="${CUDA_VISIBLE_DEVICES:-0}"
mkdir -p runs/replication
for block in "0.8B 0" "4B 0" "0.8B 1 2" "4B 1 2" "9B 0"; do
    set -- $block
    size=$1
    case "$size" in
        0.8B) threshold=11520 ;;
        4B) threshold=17408 ;;
        9B) threshold=29696 ;;
    esac
    until [ "$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits)" -ge "$threshold" ]; do
        echo "$(date -Is) waiting for $threshold MiB for $size"
        sleep 60
    done
    bash experiments/selective/run.sh replicate.py "$@" >> "runs/replication/$size.log" 2>&1
done
