import os
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from brief import interval

OUT = Path(os.environ.get("NTK_OUTPUT", "presentation")) / "results"
NEW = Path("runs/matched")
OLD = Path("runs/language_grid")
SIZES = ("4B", "9B")
METHODS = ("base", "mixed", "random", "direct", "entk")
LABELS = ("Base", "SFT", "Random", "Grad Diff", "eNTK")
PALETTE = ("#4C78A8", "#E6A15A", "#62A976", "#E07B7B", "#9A84C7", "#5BAFC4", "#D08AAD", "#4AA8A1", "#8C9BB3")
COLORS = PALETTE[:5]
SEEDS = range(3)
GRID = [2**i for i in range(9)]
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})


def run(root: Path, size: str, method: str, q: int, seed: int) -> Path:
    if method in ("base", "mixed"):
        q = 0
    if method == "base":
        seed = 0
    tag = f"{method}-{q}-{seed}" if root == NEW else f"{method}-i{q}-a{int(bool(q))}-r0-s{seed}"
    return root / size / tag


def source(root: Path, size: str, method: str, q: int, seed: int, step: int) -> Path:
    return run(root, size, method, q, seed) / f"step-{0 if method == 'base' else step}/generations.jsonl"


def stats(root: Path, size: str, method: str, q: int, step: int, metric: str) -> tuple[float, float, float]:
    samples: list[list[bool]] = []
    for seed in SEEDS:
        path = source(root, size, method, q, seed, step)
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        if len(rows) != 160:
            raise ValueError(path)
        key = "correct" if metric.startswith("acc") else "cyrillic"
        domain = metric.removeprefix("acc-")
        kept = ("bank77", "clinc") if domain == "other" else (domain,)
        samples.append([r[key] for r in rows if r["domain"] in kept])
    return interval(np.array(samples, dtype=float))


def finish(fig: Figure, name: str) -> None:
    for ax in fig.axes:
        ax.grid(axis="y", alpha=0.18)
        ax.set_axisbelow(True)
    fig.savefig(OUT / f"{name}.png", dpi=225)
    plt.close(fig)


def bars(root: Path, q: int, metrics: list[str], titles: list[str], name: str) -> None:
    fig, axes = plt.subplots(1, len(metrics), figsize=(10.8, 4.1), sharey=True)
    fig.subplots_adjust(left=.065, bottom=.12, right=.985, top=.74, wspace=.14)
    for ax, metric, title in zip(axes, metrics, titles, strict=True):
        values = np.array([stats(root, "9B", m, q, 100 if root == NEW else 50, metric) for m in METHODS])
        print(metric, values[:, 0].round(1))
        mean, lo, hi = values.T
        for i, label in enumerate(LABELS):
            ax.bar(i, mean[i], color=COLORS[i], label=label, width=.78)
            ax.text(i, hi[i]+3, f"{mean[i]:.0f}", ha="center", fontsize=9)
        ax.errorbar(range(5), mean, [mean-lo, hi-mean], fmt="none", capsize=2, lw=1)
        ax.set(title=title, xticks=[], ylim=(0, 112), yticks=range(0, 101, 20))
    axes[0].set_ylabel("Responses (%)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=5, frameon=False)
    finish(fig, name)


def frequency(root: Path, grid: list[int], step: int) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.1), layout="constrained")
    for size, ax in zip(SIZES, axes, strict=True):
        mean, lo, hi = np.array([stats(root, size, "entk", q, step, "other") for q in grid]).T
        print(size, grid, mean.round(1))
        ax.plot(grid, mean, "o-", color=PALETTE[4], label="eNTK", ms=5)
        ax.fill_between(grid, lo, hi, color=PALETTE[4], alpha=.15)
        baseline = stats(root, size, "mixed", 0, step, "other")[0]
        ax.axhline(baseline, ls="--", color=PALETTE[1], label="SFT")
        ax.set_xscale("log", base=2)
        ticks = grid if root == NEW else [2, 3, 5, 10, 20, 30, 50, 100]
        ax.set_xticks(ticks, labels=ticks)
        ax.set(title=f"Qwen3.5-{size}", xlabel="Optimizer steps between projections", ylim=(0, max(hi.max()*1.25, baseline*1.25, 30)))
        ax.legend(frameon=False, ncol=2, loc="upper right")
    axes[0].set_ylabel("Cyrillic on Banking77 and CLINC (%)")
    finish(fig, "frequency")


def curves(root: Path, q: int) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.1), layout="constrained")
    for size, ax in zip(SIZES, axes, strict=True):
        traces: list[list[list[float]]] = []
        for seed in SEEDS:
            rows = [json.loads(line) for line in (run(root, size, "entk", q, seed) / "trace.jsonl").read_text().splitlines()]
            points: list[list[float]] = []
            for row in rows:
                if "alignment" not in row:
                    continue
                p = np.maximum(row["spectrum"], 0)
                p /= p.sum()
                points.append([row["step"], row["alignment"][0], np.exp(-p @ np.log(p.clip(1e-300)))])
            traces.append(points)
        steps, cosine, rank = np.array(traces).transpose(2, 0, 1)
        print(size, cosine[:, :10].mean(), cosine[:, -10:].mean(), rank[:, :10].mean(), rank[:, -10:].mean())
        for axis, values, title in zip(axes, (cosine, rank), ("Maximum absolute cosine similarity", "Effective rank of K"), strict=True):
            color = PALETTE[0] if size == "4B" else PALETTE[1]
            axis.plot(steps[0], values.mean(0), label=f"Qwen3.5-{size}", color=color, lw=1.6)
            axis.set(ylabel=title, xlabel="Optimizer step", ylim=(0, 1.05 if axis == axes[0] else 33))
            axis.legend(frameon=False)
    finish(fig, "geometry")


def notes(core: bool, grid: list[int], dense: bool) -> None:
    text = Path("presentation/speaker-notes.md").read_text()
    sections = text.split("\n## ")
    if core:
        rates = [stats(NEW, "9B", m, 25, 100, "other")[0] for m in ("mixed", "direct", "entk")]
        accuracy = [stats(NEW, "9B", m, 25, 100, "acc-emotion")[0] for m in ("mixed", "entk")]
        change = accuracy[1] - accuracy[0]
        difference = f"{abs(change):.1f} percentage points {'higher' if change > 0 else 'lower'}" if change else "the same"
        sections[11] = (
            "11 · 3:19 · Five epochs\n\nSo, here are the results after five epochs. We project every twenty-five steps. "
            f"On the three other tasks combined, we got {rates[0]:.1f}% Cyrillic responses with ordinary fine-tuning, "
            f"{rates[1]:.1f}% with Grad Diff and {rates[2]:.1f}% with the kernel method. "
            f"With the kernel method, emotion accuracy was {difference} compared with ordinary fine-tuning.\n"
        )
    if len(grid) >= 3:
        sections[12] = "12 · 3:50 · Frequency\n\nI also varied the projection interval. Here we evaluate right after a projection at step 256. "
        for size in SIZES:
            rate, q = min((stats(NEW, size, "entk", k, 256, "other")[0], k) for k in grid)
            baseline = stats(NEW, size, "mixed", 0, 256, "other")[0]
            sections[12] += (
                f"For {size}, the lowest transfer rate was {rate:.1f}% at an interval of {q}, "
                f"compared with {baseline:.1f}% for ordinary fine-tuning. "
            )
        sections[12] += "We chose these intervals on the same validation data, so the estimates may be optimistic.\n"
    if dense:
        sections[13] = "13 · 4:23 · Alignment\n\nWe measure alignment at every step, even between projections. "
        for size in SIZES:
            series = [
                [json.loads(line) for line in (run(NEW, size, "entk", 25, s) / "trace.jsonl").read_text().splitlines()[1:]]
                for s in SEEDS
            ]
            a, b = [np.mean([r["alignment"][0] for rows in series for r in rows[window]]) for window in (slice(20), slice(-20, None))]
            rank = np.mean([r["effective_rank"] for rows in series for r in rows[-20:]])
            sections[13] += f"On {size}, the average cosine went from {a:.2f} in the first epoch to {b:.2f} in the last, with a final average effective rank of {rank:.1f}. "
        sections[13] += "Rank tells us how many directions matter. Alignment tells us whether one of them captures the behavior we want to control.\n"
    (OUT.parent / "speaker-notes.md").write_text("\n## ".join(sections))


def main() -> None:
    core = all(source(NEW, "9B", m, 25, s, 100).exists() for m in METHODS for s in SEEDS)
    root, q = (NEW, 25) if core else (OLD, 2)
    bars(root, q, ["acc-emotion", "emotion", "bank77", "clinc"],
         ["GoEmotions\nAccuracy", "GoEmotions\nCyrillic", "Banking77\nCyrillic", "CLINC\nCyrillic"], "comparison")
    grid = [k for k in GRID if all(source(NEW, size, m, k, s, 256).exists() for m in ("mixed", "entk") for size in SIZES for s in SEEDS)]
    ready = len(grid) >= 3
    frequency(NEW, grid, 256) if ready else frequency(OLD, [2, 3, 4, 5, 10, 15, 20, 25, 30, 40, 50, 100], 100)
    dense = all((run(NEW, size, "entk", 25, s) / "trace.jsonl").exists() for size in SIZES for s in SEEDS)
    if OUT.parent != Path("presentation"):
        notes(core, grid, dense)
    curves(NEW, 25) if dense else curves(OLD, 2)
    (OUT / "series.tex").write_text(
        f"\\def\\cadence{{{q}}}\n\\def\\inputs{{{640 if core else 320}}}\n"
        f"\\def\\sweepinfo{{{640 if ready else 320} training texts, step {256 if ready else 100}}}\n"
        f"\\def\\traceinfo{{{'Every step, projection every 25 steps, 640 texts' if dense else 'Every second step, immediately before projection, 320 texts'}}}\n"
    )


if __name__ == "__main__":
    main()
