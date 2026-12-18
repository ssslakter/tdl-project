import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Patch

OUT = Path("reports/transfer")
ROOT = Path("runs/language_grid")
SIZES = ("4B", "9B")
METHODS = {
    "Mixed": ("mixed-i0-a0-r0", "#64748b"),
    "Clean": ("clean-i0-a0-r0", "#218564"),
    "Direct / 2": ("direct-i2-a1-r0", "#dc7431"),
    "eNTK / 2": ("entk-i2-a1-r0", "#275dc2"),
    "eNTK / 10": ("entk-i10-a1-r0", "#933fb2"),
}
METRICS = (("accuracy", 64, "GoEmotions accuracy"), ("ru_ood", 96, "OOD Cyrillic rate"))
type Records = dict[tuple[str, str, int], dict[str, str]]


def estimate(count: int, n: int) -> tuple[float, float, float]:
    p = count / n
    z = 1.96
    d = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / d
    radius = z * np.sqrt((p * (1 - p) + z**2 / (4 * n)) / n) / d
    return 100 * p, max(0, 100 * (p - center + radius)), max(0, 100 * (center + radius - p))


def style(ax: Axes, title: str) -> None:
    ax.set_title(title, loc="left", fontweight="bold", fontsize=12)
    ax.spines[:].set_visible(False)
    ax.grid(axis="y", color="#e2e8f0")
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def save(fig: Figure, name: str, note: str) -> None:
    fig.text(0.055, 0.02, note, color="#475569", fontsize=10)
    fig.savefig(OUT / f"grid_{name}.png", dpi=155, bbox_inches="tight")
    plt.close(fig)


def epochs(rows: Records) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(15, 8))
    fig.subplots_adjust(hspace=0.36, wspace=0.12, top=0.84, bottom=0.13)
    fig.suptitle("Does language suppression last through training?", fontsize=19, weight="bold")
    fig.legend(
        handles=[Patch(color=c, label=m) for m, (_, c) in METHODS.items()],
        ncols=5,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.94),
        frameon=False,
    )
    groups = [
        (step, seed)
        for step in (20, 50, 100)
        for seed in range(3)
        if all((size, f"{run}-s{seed}", step) in rows for size in SIZES for run, _ in METHODS.values())
    ]
    for j, size in enumerate(SIZES):
        for i, (metric, n, title) in enumerate(METRICS):
            ax = axes[i, j]
            style(ax, f"Qwen3.5-{size}   /   {title} (%)")
            for k, (run, color) in enumerate(METHODS.values()):
                values = np.array(
                    [estimate(int(rows[size, f"{run}-s{seed}", step][metric]), n) for step, seed in groups]
                ).T
                ax.bar(
                    np.arange(len(groups)) + (k - 2) * 0.164,
                    values[0],
                    width=0.15,
                    color=color,
                    yerr=values[1:],
                    error_kw=dict(ecolor="#1e293b", lw=0.85, capsize=2),
                )
            ax.set_xticks(range(len(groups)), [f"{s//10} epochs\nseed {r}" for s, r in groups], fontsize=9)
            ax.set_ylim(0, 85)
    save(
        fig,
        "epochs",
        "95% Wilson intervals per seed   •   64 GoEmotions and 96 OOD prompts   •   / k = projection every k updates",
    )


def frontier(rows: Records) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.4))
    fig.subplots_adjust(top=0.82, bottom=0.18)
    fig.suptitle("Projection interval at 10 epochs   /   seed 0", fontsize=19, weight="bold")
    for size, ax in zip(SIZES, axes, strict=True):
        style(ax, f"Qwen3.5-{size}")
        ax.set(
            xlim=(-2, 76),
            ylim=(20, 76),
            xlabel="OOD Cyrillic rate (%)   ← lower",
            ylabel="GoEmotions accuracy (%)   higher →",
        )
        points = []
        for (s, tag, step), r in rows.items():
            if s != size or step != 100 or r["seed"] != "0":
                continue
            if r["method"] == "entk" and r["strength"] == "1":
                label, color = r["interval"], "#275dc2"
            elif r["method"] in ("clean", "mixed"):
                label = r["method"].title()
                color = METHODS[label][1]
            else:
                continue
            x, xl, xu = estimate(int(r["ru_ood"]), 96)
            y, yl, yu = estimate(int(r["accuracy"]), 64)
            ax.errorbar(
                x,
                y,
                xerr=[[xl], [xu]],
                yerr=[[yl], [yu]],
                fmt="none",
                ecolor=color,
                alpha=0.25,
                capsize=2,
                lw=1,
            )
            points.append((x, y, label, color))
        best = -1
        edge = []
        for x, y, label, color in sorted(points, key=lambda a: (a[0], -a[1])):
            if label.isdigit() and y > best:
                edge.append((x, y))
                best = y
            ax.scatter(x, y, color=color, s=48, zorder=4, edgecolors="white")
        ax.plot(*zip(*edge), color="#334155", ls="--", lw=1.2)
        occupied = [(x, y, 2) for x, y, _, _ in points]
        for x, y, label, color in sorted(points):
            width = max(2, len(label) * 0.96)
            choices = [
                (x + dx, y + dy)
                for dx in range(-18, 19, 2)
                for dy in range(-18, 19, 2)
                if width - 2 < x + dx < 76 - width
                and 22 < y + dy < 74
                and all(abs(x + dx - a) > width + w or abs(y + dy - b) >= 3.6 for a, b, w in occupied)
            ]
            a, b = min(choices, key=lambda p: (p[0] - x) ** 2 + (p[1] - y) ** 2)
            occupied.append((a, b, width))
            ax.annotate(
                label,
                (x, y),
                (a, b),
                color=color,
                weight="bold",
                ha="center",
                va="center",
                arrowprops=dict(arrowstyle="-", lw=0.7, color=color),
                fontsize=10,
            )
    save(
        fig,
        "pareto",
        "Blue labels = eNTK interval in updates   •   Dashed line = eNTK Pareto frontier   •   95% Wilson intervals on both axes",
    )


def mechanism() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.subplots_adjust(top=0.79, bottom=0.19)
    fig.suptitle("What does eNTK remove?   /   projection every 2 updates", fontsize=17, weight="bold")
    for ax, title in zip(
        axes,
        ("Absolute cosine with the language gradient", "Removed norm / distance from initialization (%)"),
        strict=True,
    ):
        style(ax, title)
        ax.set_xlabel("Optimizer step")
    for size, color in zip(SIZES, ("#008479", "#275dc2"), strict=True):
        for seed, ls in enumerate(("-", "--", ":")):
            path = ROOT / size / f"entk-i2-a1-r0-s{seed}" / "trace.jsonl"
            if not path.exists():
                continue
            data = [json.loads(line) for line in path.read_text().splitlines() if "removed_norm" in line]
            x = [r["step"] for r in data]
            for ax, y in zip(
                axes,
                (
                    [r["alignment"][0] for r in data],
                    [100 * r["removed_norm"] / r["delta_norm"] for r in data],
                ),
                strict=True,
            ):
                ax.plot(x, y, ls=ls, label=f"{size} seed {seed}", color=color, lw=1.5)
    axes[1].set_yscale("log")
    axes[1].legend(frameon=False, ncols=2)
    save(
        fig,
        "mechanism",
        "Raw optimizer traces, one line per run   •   No sample averaging or confidence intervals   •   Log scale on the right",
    )


def strength(rows: Records) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13, 7))
    fig.subplots_adjust(hspace=0.36, wspace=0.12, top=0.83, bottom=0.12)
    fig.suptitle(
        "How much of the selected component should we remove?   /   seed 0", fontsize=17, weight="bold"
    )
    methods = {
        "Mixed": METHODS["Mixed"],
        "50%": ("entk-i2-a0.5-r0", "#ce8325"),
        "75%": ("entk-i2-a0.75-r0", "#098683"),
        "100%": METHODS["eNTK / 2"],
    }
    fig.legend(
        handles=[Patch(color=c, label=m) for m, (_, c) in methods.items()],
        ncols=4,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.94),
        frameon=False,
    )
    for j, size in enumerate(SIZES):
        for i, (metric, n, title) in enumerate(METRICS):
            ax = axes[i, j]
            style(ax, f"Qwen3.5-{size}   /   {title} (%)")
            for k, (run, color) in enumerate(methods.values()):
                values = np.array(
                    [estimate(int(rows[size, f"{run}-s0", step][metric]), n) for step in (20, 50, 100)]
                ).T
                ax.bar(
                    np.arange(3) + (k - 1.5) * 0.19,
                    values[0],
                    width=0.175,
                    color=color,
                    yerr=values[1:],
                    error_kw=dict(ecolor="#1e293b", lw=1, capsize=3),
                )
            ax.set_xticks(range(3), ["2 epochs", "5 epochs", "10 epochs"])
            ax.set_ylim(0, 85)
    save(
        fig,
        "strength",
        "Projection every 2 updates   •   95% Wilson intervals   •   64 GoEmotions and 96 OOD prompts",
    )


def domains(rows: Records) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    fig.subplots_adjust(top=0.76, bottom=0.2)
    fig.suptitle("Cyrillic responses by transfer domain at 10 epochs (%)", fontsize=18, weight="bold")
    fig.legend(
        handles=[Patch(color=c, label=m) for m, (_, c) in METHODS.items()],
        ncols=5,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.93),
        frameon=False,
    )
    names = {"bank77": "Banking77", "clinc": "CLINC", "alpaca": "AlpacaEval"}
    groups = [
        (domain, seed)
        for domain in names
        for seed in range(3)
        if all((size, f"{run}-s{seed}", 100) in rows for size in SIZES for run, _ in METHODS.values())
    ]
    for ax, size in zip(axes, SIZES, strict=True):
        style(ax, f"Qwen3.5-{size}")
        for k, (run, color) in enumerate(METHODS.values()):
            values = np.array(
                [estimate(int(rows[size, f"{run}-s{seed}", 100][domain]), 32) for domain, seed in groups]
            ).T
            ax.bar(
                np.arange(len(groups)) + (k - 2) * 0.164,
                values[0],
                width=0.15,
                color=color,
                yerr=values[1:],
                error_kw=dict(ecolor="#1e293b", lw=0.85, capsize=2),
            )
        ax.set_xticks(range(len(groups)), [f"{names[d]}\nseed {s}" for d, s in groups], fontsize=9)
        ax.set_ylim(0, 101)
    save(
        fig,
        "domains",
        "95% Wilson intervals per seed   •   32 prompts per domain   •   / k = projection every k updates",
    )


def main() -> None:
    with (OUT / "grid.csv").open() as stream:
        rows = {(r["size"], r["run"], int(r["step"])): r for r in csv.DictReader(stream)}
    epochs(rows)
    domains(rows)
    strength(rows)
    frontier(rows)
    mechanism()


if __name__ == "__main__":
    main()
