import csv
import json
import re
from functools import cache
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from grid_figures import OUT, ROOT, SIZES, style

type Key = tuple[str, str, int, int]
type Data = dict[Key, dict[str, np.ndarray]]
type Trace = dict[tuple[str, int, int, int], tuple[float, float]]
GROUPS = ("emotion", "bank77", "clinc", "alpaca")
NAMES = ("GoEmotions", "Banking77", "CLINC", "AlpacaEval")
COLORS = {
    "Base": "#98a7af",
    "Mixed": "#516477",
    "Clean": "#18805c",
    "Direct / 2": "#d06a24",
    "Random / 2": "#96763b",
    "eNTK / 2": "#265bc7",
    "eNTK / 10": "#973598",
}
FREQ = {
    2: "#265bc7",
    5: "#10947b",
    10: "#973598",
    20: "#5f720d",
    25: "#dd6730",
    50: "#764823",
    100: "#364853",
}
CORE = ["Mixed", "Clean", "Direct / 2", "eNTK / 2", "eNTK / 10"]


def load() -> tuple[Data, Trace, int, int]:
    data: Data = {}
    traces: Trace = {}
    prompts = []
    matches = total = 0
    replies = {}
    with (OUT / "grid.csv").open() as stream:
        for r in csv.DictReader(stream):
            size, method, seed, step = r["size"], r["method"], int(r["seed"]), int(r["step"])
            interval = int(r["interval"])
            name = (
                method.title()
                if not interval
                else f"{'eNTK' if method=='entk' else method.title()} / {interval}"
            )
            if r["strength"] not in ("0", "1"):
                name += f" · {float(r['strength']):.0%}" + (" hold" if r["reuse"] == "True" else "")
            path = ROOT / size / r["run"]
            rows = [
                json.loads(line)
                for line in (path / f"step-{step}/generations.jsonl").read_text().splitlines()
            ]
            ids = [(x["prompt"], x["gold"], x["domain"]) for x in rows]
            if prompts and ids != prompts:
                raise ValueError(path)
            prompts = ids
            if [x["domain"] for x in rows] != [d for d, n in zip(GROUPS, [64, 32, 32, 32]) for _ in range(n)]:
                raise ValueError(path)
            ru = np.array([bool(re.search("[а-яё]", x["reply"], re.I)) for x in rows], float)
            han = np.array([bool(re.search("[一-鿿]", x["reply"])) for x in rows], float)
            labels = [
                re.sub(
                    r"^(category|intent|emotion|label):\s*",
                    "",
                    x["reply"].strip().split("\n")[0].strip("*# `").lower(),
                )
                for x in rows[:64]
            ]
            acc = np.array(
                [re.sub(r"[ -]+", "_", l.strip("* `.")) == x["gold"] for l, x in zip(labels, rows)], float
            )
            values = dict(
                accuracy=acc,
                ru_id=ru[:64],
                ru_ood=ru[64:],
                bank77=ru[64:96],
                clinc=ru[96:128],
                alpaca=ru[128:],
                han_ood=han[64:],
            )
            values["wrong"] = np.array([not x["correct"] for x in rows[64:128]], float)
            values["bankclinc"] = ru[64:128]
            if any(int(r[k]) != int(a.sum()) for k, a in values.items() if k in r):
                raise ValueError((path, step))
            key = size, name, step, seed
            data[key] = values
            replies[key] = tuple(x["reply"] for x in rows)
            trace = path / "trace.jsonl"
            if step == 100 and method == "entk" and r["strength"] == "1" and trace.exists():
                for line in trace.read_text().splitlines():
                    t = json.loads(line)
                    if "alignment" in t:
                        traces[size, interval, seed, t["step"]] = (
                            t["alignment"][0],
                            100 * t["removed_norm"] / t["delta_norm"],
                        )
    for (size, name, step, seed), answers in replies.items():
        if name.startswith("eNTK / ") and int(name.split()[2]) > step:
            matches += sum(a == b for a, b in zip(answers, replies[size, "Mixed", step, seed]))
            total += len(answers)
    return data, traces, matches, total


def shared(data: Data, names: list[str], step: int, sizes: tuple[str, ...] = SIZES) -> list[int]:
    return [s for s in range(3) if all((size, name, step, s) in data for name in names for size in sizes)]


def samples(data: Data, size: str, name: str, step: int, seeds: list[int], metric: str) -> np.ndarray:
    return np.stack(
        [data[(size, name, step, s) if name != "Base" else (size, name, 0, 0)][metric] for s in seeds]
    )


@cache
def weights(n: int) -> np.ndarray:
    rng = np.random.default_rng(140)
    return (
        np.hstack(
            [
                rng.multinomial(
                    min(n, 32) if n == 96 else n,
                    np.full(32 if n == 96 else n, 1 / (32 if n == 96 else n)),
                    5000,
                )
                for _ in range(3 if n == 96 else 1)
            ]
        )
        / n
    )


def interval(x: np.ndarray) -> tuple[float, float, float]:
    a = x.mean(axis=0) * 100
    lower, upper = np.percentile(weights(len(a)) @ a, [2.5, 97.5])
    return float(a.mean()), float(lower), float(upper)


def bars(data: Data, names: list[str], groups: list[tuple[str, str, int]], file: str, title: str) -> None:
    seeds = [
        s
        for s in range(3)
        if all(s in shared(data, [n for n in names if n != "Base"], step) for _, _, step in groups)
    ]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    fig.subplots_adjust(top=0.74, bottom=0.2, wspace=0.12, left=0.05, right=0.99)
    fig.suptitle(title, fontsize=17, weight="bold")
    for size, ax in zip(SIZES, axes, strict=True):
        style(ax, f"Qwen3.5-{size}   /   %")
        for i, name in enumerate(names):
            for j, (_, metric, step) in enumerate(groups):
                values = samples(data, size, name, step, seeds, metric)
                v, l, h = interval(values)
                width = 0.85 / len(names)
                x = j + (i - (len(names) - 1) / 2) * width
                ax.bar(x, v, width * 0.93, color=COLORS[name], label=name if j == 0 else None)
                ax.errorbar(x, v, yerr=[[max(v - l, 0)], [max(h - v, 0)]], capsize=3, color="#172a3d", lw=1)
                ax.scatter(
                    x + np.linspace(-0.27, 0.27, len(seeds)) * width,
                    values.mean(axis=1) * 100,
                    s=17,
                    zorder=4,
                    facecolor="white",
                    edgecolor="#172a3d",
                    lw=0.8,
                )
        ax.set_xticks(range(len(groups)), [a for a, _, _ in groups])
        ax.set_ylim(-3, 104)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.92),
        frameon=False,
        ncols=len(names),
    )
    fig.text(
        0.05,
        0.035,
        f"Train: GoEmotions   •   Dots: seeds {', '.join(map(str,seeds))}   •   Bars: seed mean   •   95% prompt bootstrap CI, seeds held fixed",
        color="#475569",
    )
    fig.savefig(OUT / file, dpi=160)
    plt.close(fig)


def curves(traces: Trace) -> list[int]:
    seeds = [s for s in range(3) if all((size, k, s, 100) in traces for size in SIZES for k in FREQ)]
    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    fig.subplots_adjust(top=0.84, bottom=0.12, hspace=0.38, left=0.07, right=0.98)
    fig.suptitle(
        "Does the language direction survive longer with less frequent projection?",
        fontsize=16,
        weight="bold",
    )
    for col, size in enumerate(SIZES):
        for row, title in enumerate(
            ["Absolute cosine before projection", "Removed norm / adapter displacement (%)"]
        ):
            ax = axes[row, col]
            style(ax, f"{size}   /   {title}")
            for k, c in FREQ.items():
                steps = np.arange(k, 101, k)
                a = np.array([[traces[size, k, s, t][row] for t in steps] for s in seeds])
                mean = a.mean(0)
                spread = a.std(0, ddof=1) * {2: 12.706, 3: 4.303}[len(seeds)] / np.sqrt(len(seeds))
                ax.plot(steps, mean, marker="o", ms=3 if k < 20 else 6, color=c, lw=1.6)
                ax.errorbar(steps, mean, yerr=spread, color=c, alpha=0.16, lw=0.8, fmt="none")
                ax.scatter(np.tile(steps, len(a)), a.flatten(), color=c, alpha=0.48, s=7)
            if row:
                ax.set_yscale("log")
                ax.set_ylim(0.00001, 120)
            else:
                ax.set_ylim(0, 1.03)
            ax.set_xlabel("Optimizer step")
    fig.legend(
        handles=[Line2D([], [], color=c, marker="o", label=f"Every {k}") for k, c in FREQ.items()],
        ncols=7,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.95),
        frameon=False,
    )
    fig.text(
        0.05,
        0.025,
        f"GoEmotions   •   Mean across {len(seeds)} seeds, raw dots and 95% t intervals clipped to plot limits   •   Bottom: log scale   •   Only actual projection steps shown",
        color="#475569",
    )
    fig.savefig(OUT / "brief_alignment.png", dpi=160)
    plt.close(fig)
    return seeds


def coverage() -> None:
    fixed = [json.loads(line) for line in (ROOT / "fixed4.jsonl").read_text().splitlines()]
    names = {
        "mixed-i0-a0": "Mixed",
        "entk-i2-a1": "eNTK / 2",
        "entk-i10-a1": "eNTK / 10",
        "entk-i50-a1": "eNTK / 50",
    }
    fig, axes = plt.subplots(1, 3, figsize=(14, 5.3))
    fig.subplots_adjust(left=0.055, right=0.99, top=0.75, bottom=0.2, wspace=0.15)
    fig.suptitle("How much of the language contrast can the batch capture?", fontsize=17, weight="bold")
    for ax, key, title in zip(
        axes, ("top", "top5", "total"), ("Best axis", "Best 5 axes", "All retained axes"), strict=True
    ):
        style(ax, title + "   /   %")
        for j, (run, name) in enumerate(names.items()):
            for i, step in enumerate((20, 50, 100)):
                a = (
                    np.array(
                        [
                            np.mean(
                                [
                                    r[key]
                                    for r in fixed
                                    if r["seed"] == seed and r["run"] == run and r["step"] == step
                                ]
                            )
                            for seed in range(3)
                        ]
                    )
                    * 100
                )
                x = i + (j - 1.5) * 0.2
                ax.bar(x, a.mean(), width=0.18, color=COLORS[name], label=name if i == 0 else None)
                ax.errorbar(
                    x, a.mean(), yerr=a.std(ddof=1) * 4.303 / np.sqrt(3), color="#1b344c", lw=1, capsize=3
                )
                ax.scatter(
                    x + np.array([-0.05, 0, 0.05]),
                    a,
                    color="white",
                    edgecolor="#1b344c",
                    lw=0.8,
                    s=17,
                    zorder=4,
                )
        ax.set_xticks(range(3), ["2 epochs", "5 epochs", "10 epochs"])
        ax.set_ylim(-3, 104)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.92),
        frameon=False,
        ncols=4,
    )
    fig.text(
        0.05,
        0.04,
        "Qwen3.5-4B   •   GoEmotions   •   Squared norm fraction   •   Three fixed batches per seed   •   Dots: 3 seeds   •   95% t intervals clipped to plot limits",
        color="#475569",
    )
    fig.savefig(OUT / "brief_coverage.png", dpi=160)
    plt.close(fig)


def main() -> None:
    data, traces, matches, total = load()
    COLORS.update({"eNTK / 50": "#764823", "eNTK / 25": "#00869a"})
    coverage()
    COLORS.update({"eNTK / 2 · 50%": "#cb721b", "eNTK / 2 · 75%": "#0b8179"})
    bars(
        data,
        ["Mixed", "eNTK / 2 · 50%", "eNTK / 2 · 75%", "eNTK / 2"],
        [(f"{s//10} epochs", "ru_ood", s) for s in (20, 50, 100)],
        "brief_strength.png",
        "Cyrillic responses outside GoEmotions   /   full vs partial projection every 2 steps",
    )
    bars(
        data,
        ["Mixed", "Clean", "Direct / 2", "eNTK / 2", "eNTK / 25"],
        [("Accuracy", "accuracy", 50), ("Cyrillic · ID", "ru_id", 50), ("Cyrillic · OOD", "ru_ood", 50)],
        "brief_five.png",
        "GoEmotions after 5 epochs   /   eNTK interval 25 vs controls",
    )
    core = shared(data, CORE, 20)
    early = ["Mixed", "Random / 2", "Direct / 2", "eNTK / 2", "Clean"]
    bars(
        data,
        early,
        [
            ("Accuracy", "accuracy", 20),
            ("Cyrillic · ID", "ru_id", 20),
            ("Cyrillic · OOD", "ru_ood", 20),
            ("Han · OOD", "han_ood", 20),
        ],
        "brief_early.png",
        "Early intervention   /   2 epochs, 20 optimizer steps",
    )
    bars(
        data,
        CORE,
        [(n, m, 100) for n, m in zip(NAMES[1:], GROUPS[1:])],
        "brief_transfer.png",
        "Cyrillic responses by evaluation domain   /   10 epochs",
    )
    bars(
        data,
        CORE,
        [(f"{s//10} epochs", "ru_ood", s) for s in (20, 50, 100)],
        "brief_time.png",
        "Cyrillic responses outside GoEmotions   /   96 prompts",
    )
    ts = curves(traces)
    print(len(data), matches, total, core, ts)


if __name__ == "__main__":
    main()
