from pathlib import Path

from transfer import Study
from transfer_extra import language

if __name__ == "__main__":
    study = Study("4B")
    for interval in (10, 2):
        for seed in (1, 2):
            language(
                study.engine, "emotion", 80, "entk", False, seed, Path("runs/frequency/4B"), interval=interval
            )
