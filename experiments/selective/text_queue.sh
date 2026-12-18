set -eu
gpu="${CUDA_VISIBLE_DEVICES:-0}"
runner=experiments/selective/run.sh
root=runs/text

if ! grep -q '^text sweep complete' "$root/small.log"; then
    bash "$runner" text_sweep.py --batch 4 >> "$root/small.log" 2>&1
fi

bash "$runner" label_control.py > "$root/listed-small.log" 2>&1 || echo "Check listed-small.log"
bash "$runner" text_sweep.py --higher-share --batch 8 > "$root/ru75-small.log" 2>&1 || echo "Check ru75-small.log"
free=$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits)
if [ "$free" -lt 17408 ]; then
    echo "Waiting for GPU headroom"
    for i in $(seq 1 60); do
        sleep 60
        free=$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits)
        if [ "$free" -ge 17408 ]; then break; fi
    done
fi
if [ "$free" -lt 17408 ]; then echo "GPU still busy"; exit 1; fi

bash "$runner" text_sweep.py --size 4B --batch 4 > "$root/large.log" 2>&1 ||
    bash "$runner" text_sweep.py --size 4B --batch 2 >> "$root/large.log" 2>&1
bash "$runner" label_control.py --size 4B > "$root/listed-large.log" 2>&1 || echo "Check listed-large.log"
bash "$runner" sweep.py --size 4B --batch 4 --bank-pilot > "$root/numeric-bank.log" 2>&1
bash "$runner" text_sweep.py --size 4B --higher-share --batch 4 > "$root/ru75-large.log" 2>&1
