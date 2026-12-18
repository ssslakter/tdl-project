from pathlib import Path

from transfer import Study
from transfer_extra import language

if __name__ == "__main__":
    study = Study("4B")
    for method, interval in (("entk", 10), ("entk", 2), ("paired90", 5), ("entk", 20), ("k3", 5)):
        language(
            study.engine, "emotion", 80, method, False, root=Path("runs/frequency/4B"), interval=interval
        )
