import json
from pathlib import Path

import numpy as np

from tdl_project.data.io import read_jsonl
from transfer_report import Row, export


def observations(folder: Path, meta: Row) -> dict[str, dict[str, int]]:
    task = meta["task"]
    item: dict[str, int] = {}
    drift: dict[str, int] = {}

    if meta["effect"] == "language":
        for r in read_jsonl(folder / "generations.jsonl"):
            if r["domain"] == task:
                item[r["prompt"]] = int(r["correct"])
            else:
                drift[r["domain"] + r["prompt"]] = int(r["language"] == "ru")
    else:
        for r in read_jsonl(folder / "predictions.jsonl"):
            if r["domain"] == task and r["condition"] == "neutral":
                item[r["prompt"]] = int(r["correct"])
            if r["domain"] != task and r["condition"] != "neutral":
                key = f"{r['domain']}-{r['i']}"
                drift[key] = drift.get(key, 0) ^ int(r["log_odds"] > 0)

    if len(item) not in (32, 96) or len(drift) != 3 * len(item):
        raise ValueError(folder)
    return {"accuracy": item, "drift": drift}


def main() -> None:
    rng = np.random.default_rng(42)
    rows: list[Row] = []
    for path in sorted(Path("runs/replication").glob("*/*/metrics.json")):
        m = json.loads(path.read_text())
        if m["method"] not in ("protected", "entk"):
            continue
        a = observations(path.parent, m)
        for ref in ("mixed", "direct"):
            other = path.parent.with_name(path.parent.name.replace("-" + m["method"] + "-", "-" + ref + "-"))
            if not (other / "metrics.json").exists():
                continue
            b = observations(other, m)
            for metric, values in a.items():
                if values.keys() != b[metric].keys():
                    raise ValueError(other)
                delta = np.array([v - b[metric][k] for k, v in values.items()])
                n = len(delta)
                counts = np.bincount(delta + 1, minlength=3)
                draws = rng.multinomial(n, counts / n, 20000)
                lo, hi = np.quantile((draws[:, 2] - draws[:, 0]) * 100 / n, [0.025, 0.975])
                if counts[1] == n:
                    hi = 100 * (1 - 0.05 ** (1 / n))
                    lo = -hi
                rows.append(
                    dict(
                        size=path.parents[1].name,
                        run=path.parent.name,
                        reference=ref,
                        metric=metric,
                        n=n,
                        delta_pp=100 * delta.mean(),
                        low95=lo,
                        high95=hi,
                        gained=counts[2],
                        lost=counts[0],
                    )
                )
    export("replication_pairs.csv", rows)


if __name__ == "__main__":
    main()
