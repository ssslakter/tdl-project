set -eu
gpu="${CUDA_VISIBLE_DEVICES:-0}"
runner=experiments/selective/run.sh
root=runs/selective

bash "$runner" report.py --judge
grep -q '^sweep complete' "$root/sweep.log" || exit 1
bash "$runner" controls.py
bash "$runner" report.py
free=$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits)
if [ "$free" -ge 18432 ]; then
    bash "$runner" sweep.py --size 4B --batch 8 > "$root/4B.log" 2>&1
    bash "$runner" report.py --size 4B --judge
fi
