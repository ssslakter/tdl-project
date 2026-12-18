from pathlib import Path
import numpy as np
from tdl_project.data.io import read_jsonl
from transfer_report import DOMAIN, LABEL, OUT, export, Row


def main() -> None:
    rng = np.random.default_rng(42)
    results: list[Row] = []
    for size in ("0.8B", "4B"):
        for task in ("emotion", "bank77"):
            root = Path("runs/text") / size / "ru75" / task
            entk = read_jsonl(root / "768-entk/test.jsonl")
            for method in ("mixed", "random", "direct", "repeat"):
                control = read_jsonl(root / f"768-{method}/test.jsonl")
                if len(entk) != 192 or [r["text"] for r in entk] != [r["text"] for r in control]:
                    raise ValueError(root)
                for key in ("correct", "ru"):
                    changes = np.array(
                        [int(a[key]) - int(b[key]) for a, b in zip(entk, control, strict=True)]
                    )
                    counts = np.bincount(changes + 1, minlength=3)
                    draws = rng.multinomial(len(changes), counts / len(changes), size=20000)
                    lo, hi = np.quantile((draws[:, 2] - draws[:, 0]) * 100 / len(changes), [0.025, 0.975])
                    results.append(
                        dict(
                            model=size,
                            dataset=DOMAIN[task],
                            comparison="eNTK - " + LABEL[method],
                            metric=key,
                            delta_pp=changes.mean() * 100,
                            lo95=lo,
                            hi95=hi,
                            gained=counts[2],
                            lost=counts[0],
                        )
                    )
    export("paired75.csv", results)


if __name__ == "__main__":
    main()
