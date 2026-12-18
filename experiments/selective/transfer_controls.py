import csv
from pathlib import Path

from tdl_project.data.io import read_jsonl
from transfer_report import OUT, export

ROOT = Path("runs/text/0.8B")


def main() -> None:
    with (OUT / "data_controls.csv").open() as stream:
        controls = list(csv.DictReader(stream))

    listed = []
    for task in ("emotion", "bank77"):
        gold = read_jsonl(ROOT.parent / task / "test.jsonl")
        for record in controls:
            if record["task"] != task or record["split"] != "test":
                continue

            folder = ROOT / task / record["setting"]
            for name in ("test", "listed-test"):
                if name == "listed-test" and record["setting"] == "768-random":
                    continue
                data = read_jsonl(folder / f"{name}.jsonl")
                for row, source in zip(data, gold, strict=True):
                    if (row["text"], row["gold"]) != (source["text"], source["gold"]):
                        raise ValueError(folder)

                count = sum(r["prediction"] == r["gold"] for r in data)
                if name == "test":
                    if count != int(record["correct"]):
                        raise ValueError(folder)
                    continue

                listed.append(
                    dict(
                        task=task,
                        setting=record["setting"],
                        split="test",
                        n=len(data),
                        correct=count,
                        valid=sum(r["valid"] for r in data),
                    )
                )
    export("listed.csv", listed)


if __name__ == "__main__":
    main()
