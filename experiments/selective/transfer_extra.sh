set -eu
grep -q '^binary complete' runs/transfer/log || bash experiments/selective/run.sh transfer.py >> runs/transfer/log 2>&1
bash experiments/selective/run.sh transfer_extra.py
