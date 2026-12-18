import sys
from pathlib import Path

from transfer import Study
from transfer_extra import language
from sweep import save, train
from text_data import TEXT
from text_sweep import evaluate
from tdl_project.data.io import read_jsonl


def confirm(study: Study, root: Path) -> None:
    rows = read_jsonl(TEXT / "bank77" / "targets.jsonl")
    data = rows[:768]
    for j, row in enumerate([r for r in data if not r["shift"]]):
        if (j // 16) % 2 == 0:
            row["shift"] = True
    if sum(r["shift"] for r in data) != 576:
        raise ValueError("Expected 75% Russian")

    for seed in (1, 2):
        for method in ("mixed", "direct", "entk"):
            out = root / f"confirm75-{method}-{seed}"
            if (out / "test.json").exists():
                continue
            out.mkdir(parents=True, exist_ok=True)
            study.engine.reset(seed, False)
            save(
                out / "config.json",
                train(study.engine, "bank77", method, seed, "explanation", out, data, rows[768:], 48, 16),
            )
            result = evaluate(study.engine, "bank77", "test", out, 8)
            save(out / "test.json", result)
            print(out, result)


def main(size: str) -> None:
    root = Path("runs/replication") / size
    study = Study(size, root)
    if size == "4B" and "1" in sys.argv[2:]:
        confirm(study, root)

    for seed in map(int, sys.argv[2:]):
        for task in ("emotion", "bank77"):
            if seed == 0:
                study.run(task, "agree", 0, "base")
                language(study.engine, task, 0, "base", True, root=root)
            for fa in (False, True):
                schedule = "periodic-fa" if fa else "periodic"
                for method in ("mixed", "direct", "entk", "protected", "clean"):
                    rate = 0 if method == "clean" else 80
                    study.run(task, "agree", rate, method, seed, schedule=schedule)
                    language(study.engine, task, rate, method, False, seed, root, fa)
    print("replication complete", size)


if __name__ == "__main__":
    main(sys.argv[1])
