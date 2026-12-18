set -eu
export PYTHONPATH="$PWD/src"
export MPLBACKEND=Agg
report() {
    .venv/bin/python experiments/selective/paired.py
    .venv/bin/python experiments/selective/replication_pairs.py
    .venv/bin/python experiments/selective/transfer_report.py
    date -Is
}

session="${WATCH_SESSION:-}"
last=-1
if [ -n "$session" ]; then
    while tmux has-session -t "=$session" 2>/dev/null; do
        count=$(find runs/replication -name metrics.json -o -name test.json | wc -l)
        if [ "$count" -ne "$last" ]; then
            report
            last=$count
        fi
        sleep 300
    done
fi
report
