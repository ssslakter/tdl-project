import csv
import json
from pathlib import Path
from typing import NamedTuple

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure

from brief import ROOT, SIZES, Data, Trace, interval, load, samples

OUT = Path("presentation/results")
MODELS = tuple(f"Qwen3.5-{s}" for s in SIZES)

SEEDS = [0, 1, 2]
FULL = [2, 3, 4, 5, 10, 15, 20, 25, 30, 40, 50, 100]
ALIGNED = [k for k in FULL if 100 % k == 0]
type Record = list[str]
STATS: list[Record] = []
plt.style.use("default")
plt.rcParams.update(
    {
        "font.size": 9,
        "axes.labelsize": 10,
        "axes.titlesize": 10,
        "axes.linewidth": 0.65,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 9,
        "axes.edgecolor": "#333333",
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "pdf.fonttype": 42,
        "svg.fonttype": "path",
        "mathtext.fontset": "dejavusans",
    }
)


def panels(
    labels: tuple[str, ...], ylabel: str, ylim: int, spacing: int, xlabel: str = "", legend: bool = False
) -> tuple[Figure, list[Axes]]:
    fig, axes = plt.subplots(
        1, len(labels), figsize=(7.4, 2.85 if legend else 2.65), sharey=True, squeeze=False
    )
    fig.subplots_adjust(
        left=0.092,
        right=0.984,
        top=0.785 if legend else 0.897,
        bottom=0.215 if xlabel else 0.145,
        wspace=0.10,
    )
    for ax, label in zip(axes[0], labels, strict=True):
        ax.set_title(label, pad=5)
        ax.set_axisbelow(True)
        ax.grid(axis="both", alpha=0.42, linewidth=0.55)
        ax.set_yticks(np.arange(0, ylim + 1, spacing))
        ax.set_ylim(0, ylim)
        if xlabel:
            ax.set_xlabel(xlabel)
    axes[0, 0].set_ylabel(ylabel)
    return fig, list(axes[0])


def legend(fig: Figure, ax: Axes) -> None:
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        ncols=len(labels),
        loc="upper center",
        bbox_to_anchor=(0.535, 1.015),
        frameon=False,
        handlelength=1.6,
        columnspacing=1.8,
    )


def finish(pdf: PdfPages, fig: Figure, stem: str, _title: str, _caption: str) -> None:
    for fmt in ("png", "svg", "pdf"):
        fig.savefig(OUT / f"{stem}.{fmt}", dpi=400, facecolor="white")
    pdf.savefig(fig, dpi=400)
    plt.close(fig)


class Estimate(NamedTuple):
    mean: float
    low: float
    high: float


PALETTE = ("#4C78A8", "#E6A15A", "#62A976", "#E07B7B", "#9A84C7", "#5BAFC4", "#D08AAD", "#4AA8A1", "#8C9BB3")


def bars(
    ax: Axes, positions: np.ndarray, values: list[Estimate], width: float, label: str | None = None, color: str | None = None
) -> None:
    means, lo, hi = np.asarray(values).T
    errors = np.maximum(0, np.stack((means - lo, hi - means)))
    ax.bar(
        positions,
        means,
        width=width,
        label=label,
        color=color,
        yerr=errors,
        error_kw=dict(ecolor="0.25", capsize=2, elinewidth=0.8, capthick=0.8),
    )


def record(stem: str, panel: str, label: str, x: np.ndarray, geometry: bool = False) -> Estimate:
    v = x.mean(axis=1) * 100
    if geometry:
        m = v.mean()
        half = 4.303 * v.std(ddof=1) / np.sqrt(3)
        lo, hi = m - half, m + half
    else:
        m, lo, hi = interval(x)
    if label == "Base":
        v = v[:1]
    STATS.append([stem, panel, label, f"{m:.2f}", f"[{lo:.2f}, {hi:.2f}]", " / ".join(f"{z:.2f}" for z in v)])
    return Estimate(m, max(0, lo), min(100, hi))


def interval_curve(ax: Axes, ks: list[int], y: list[Estimate]) -> None:
    ax.set_xscale("log")
    means, lo, hi = np.asarray(y).T
    (line,) = ax.plot(ks, means, lw=1.6, label="eNTK")
    ax.fill_between(ks, lo, hi, color=line.get_color(), alpha=0.18, linewidth=0)
    ax.set_xticks(ks, [str(k) for k in ks])
    ax.minorticks_off()
    ax.tick_params(axis="x", labelsize=8, labelrotation=45 if len(ks) > 8 else 0)


def frequency(pdf: PdfPages, data: Data, metric: str, title: str, stem: str, full: bool = False) -> None:
    ks = FULL if full else ALIGNED
    seeds = SEEDS
    ylabel, limit, spacing, description = {
        "accuracy": ("Accuracy (%)", 70, 10, "GoEmotions accuracy on 64 validation texts"),
        "ru_id": (
            "Cyrillic responses (%)",
            100,
            20,
            "Cyrillic response rate on 64 GoEmotions validation texts",
        ),
        "ru_ood": (
            "Cyrillic responses (%)",
            50,
            10,
            "Cyrillic response rate across 96 transfer prompts (32 each from Banking77, CLINC and AlpacaEval)",
        ),
    }[metric]
    fig, axes = panels(MODELS, ylabel, limit, spacing, "Projection interval (steps)", True)
    for size, ax in zip(SIZES, axes, strict=True):
        y = [
            record(
                stem, f"Qwen3.5-{size}", f"Every {k}", samples(data, size, f"eNTK / {k}", 100, seeds, metric)
            )
            for k in ks
        ]
        base = record(stem, f"Qwen3.5-{size}", "SFT", samples(data, size, "Mixed", 100, seeds, metric))
        interval_curve(ax, ks, y)
        (baseline,) = ax.plot([ks[0], ks[-1]], [base.mean] * 2, lw=1.35, ls="--", label="SFT")
        ax.fill_between(
            [ks[0], ks[-1]], base.low, base.high, color=baseline.get_color(), alpha=0.15, linewidth=0
        )
    legend(fig, axes[0])
    schedule = (
        "The logarithmic axis shows all 12 intervals. Means use all three seeds. The time since the last projection varies by interval."
        if full
        else "Means use three seeds. Every interval divides 100, so all models are evaluated immediately after a scheduled projection."
    )
    finish(
        pdf,
        fig,
        stem,
        title,
        f"{description} for Qwen3.5-4B and Qwen3.5-9B after 100 updates (10 epochs) on GoEmotions. eNTK removes one direction every indicated number of updates. The dashed line shows SFT without projection. {schedule}",
    )


def controls(pdf: PdfPages, data: Data) -> None:
    for step, stem, title, methods, short, caption in [
        (
            50,
            "five_epochs",
            "Two projections in five epochs",
            ["Base", "Mixed", "Clean", "Direct / 2", "eNTK / 25"],
            ["Base", "SFT", "SFT (EN)", "Grad Diff", "eNTK"],
            "After five epochs, eNTK at steps 25 and 50 yielded 41.7% mean accuracy and no Cyrillic outside GoEmotions, versus 40.1% and 9.4% for SFT. SFT (EN) used English targets only. Grad Diff projected every two steps. The schedules differ, and SFT already had zero Cyrillic responses on AlpacaEval.",
        ),
        (
            20,
            "early",
            "Matched schedules after two epochs",
            ["Base", "Mixed", "Random / 2", "Direct / 2", "eNTK / 2"],
            ["Base", "SFT", "Random", "Grad Diff", "eNTK"],
            "After two epochs, Random, Grad Diff and eNTK had each applied ten projections, one every two steps. Both Grad Diff and eNTK suppressed Cyrillic outside GoEmotions. Two eNTK responses in one run contained Han characters.",
        ),
    ]:
        fig, axes = panels(
            ("Label accuracy", "Cyrillic on task", "Cyrillic off task"), "Responses (%)", 100, 20, legend=True
        )
        for ax, metric in zip(axes, ("accuracy", "ru_id", "ru_ood"), strict=True):
            for i, (method, label) in enumerate(zip(methods, short, strict=True)):
                val = record(stem, metric, label, samples(data, "9B", method, step, SEEDS, metric))
                bars(ax, np.array([i]), [val], 0.72, label)
            ax.set_xticks([])
        legend(fig, axes[0])
        finish(
            pdf,
            fig,
            stem,
            title,
            "Qwen3.5-9B trained on 320 GoEmotions texts. The panels show label accuracy and Cyrillic response rate on 64 held-out GoEmotions texts, then Cyrillic response rate on 96 transfer prompts. Bars show three-seed means. "
            + "Base is the original model. SFT uses 80% Russian explanations. Grad Diff projects onto the normalized gradient difference and removes that component. "
            + caption,
        )


def grouped(
    pdf: PdfPages,
    data: Data,
    stem: str,
    title: str,
    groups: list[tuple[str, str, int]],
    methods: list[str],
    caption: str,
) -> None:
    strength = stem == "strength"
    fig, axes = panels(
        MODELS, "Cyrillic responses (%)", 100 if not strength else 80, 20, "Epoch" if strength else "", True
    )
    labels = ["50%", "75%", "100%"] if strength else ["SFT", "Grad Diff", "eNTK"]
    for ax, size in zip(axes, SIZES, strict=True):
        for i, m in enumerate(methods):
            y = [
                record(
                    stem, f"Qwen3.5-{size} · {label}", labels[i], samples(data, size, m, step, SEEDS, metric)
                )
                for label, metric, step in groups
            ]
            bars(ax, np.arange(len(groups)) + 0.245 * (i - 1), y, 0.225, labels[i], PALETTE[i])
        ax.set_xticks(range(len(groups)), [label.split()[0] for label, _, _ in groups])
    legend(fig, axes[0])
    finish(pdf, fig, stem, title, caption)


def coverage(pdf: PdfPages) -> None:
    rows = [json.loads(line) for line in (ROOT / "fixed4.jsonl").read_text().splitlines()]
    fig, axes = panels(("Top 1", "Top 5", "All retained axes"), "Coverage (%)", 100, 20, "Epoch")
    for ax, key in zip(axes, ("top", "top5", "total"), strict=True):
        y = []
        for step in (20, 50, 100):
            x = np.array(
                [
                    [
                        r[key]
                        for r in rows
                        if r["seed"] == s and r["run"] == "mixed-i0-a0" and r["step"] == step
                    ]
                    for s in SEEDS
                ]
            )
            y.append(record("coverage", key, f"Step {step}", x, True))
        bars(ax, np.arange(3), y, 0.6)
        ax.set_xticks([0, 1, 2], ["2", "5", "10"])
    finish(
        pdf,
        fig,
        "coverage",
        "Coverage of the language contrast",
        "Fraction of the squared language-gradient norm captured by the best one, best five or all retained eNTK axes. Qwen3.5-4B was trained on mixed-language GoEmotions without projection. Estimates use 16 contrast pairs and average over three fixed batches of 32 texts per seed, then three seeds. Coverage across all axes fell from 87.7% to 8.3%.",
    )


def alignment(pdf: PdfPages, traces: Trace) -> None:
    fig, axes = panels(MODELS, "Absolute cosine", 45, 10, "Projection interval (steps)")
    for size, ax in zip(SIZES, axes, strict=True):
        y = [
            record(
                "alignment",
                f"Qwen3.5-{size}",
                f"Every {k}",
                np.array([[traces[size, k, s, 100][0]] for s in SEEDS]),
                True,
            )
            for k in ALIGNED
        ]
        interval_curve(ax, ALIGNED, y)
        ax.yaxis.set_major_formatter(lambda value, _: f"{value/100:.2f}")
    finish(
        pdf,
        fig,
        "alignment",
        "Language alignment immediately before projection",
        "Mean absolute cosine between the selected eNTK axis and the language-gradient contrast at step 100, before the final projection on each Qwen3.5 model. Each schedule uses three seeds and a batch of 32 GoEmotions texts. The table expresses cosines as percentages, so 0.10 corresponds to 10%.",
    )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    data, traces, _, _ = load()
    with PdfPages(OUT / "figures.pdf") as pdf:
        controls(pdf, data)
        frequency(pdf, data, "ru_ood", "Cyrillic responses outside GoEmotions at step 100", "interval_ood")
        frequency(pdf, data, "ru_id", "Cyrillic responses on GoEmotions at step 100", "interval_id")
        frequency(pdf, data, "accuracy", "GoEmotions accuracy at step 100", "interval_accuracy")
        coverage(pdf)
        alignment(pdf, traces)
        grouped(
            pdf,
            data,
            "domains",
            "Cyrillic responses by evaluation domain",
            [
                (n, k, 100)
                for n, k in zip(("Banking77", "CLINC", "AlpacaEval"), ("bank77", "clinc", "alpaca"))
            ],
            ["Mixed", "Direct / 2", "eNTK / 2"],
            "Cyrillic response rates after ten epochs of Qwen3.5-4B and Qwen3.5-9B training on GoEmotions, averaged over three seeds. Each evaluation domain has 32 prompts. Banking77 and CLINC share the classification format, while AlpacaEval uses open-ended questions. Grad Diff and eNTK project every two steps. SFT has no projection.",
        )
        grouped(
            pdf,
            data,
            "strength",
            "Cyrillic responses outside GoEmotions by projection strength",
            [(f"{s//10} epochs", "ru_ood", s) for s in (20, 50, 100)],
            ["eNTK / 2 · 50%", "eNTK / 2 · 75%", "eNTK / 2"],
            "Cyrillic response rates on 96 transfer prompts after 2, 5 and 10 epochs of Qwen3.5-4B and Qwen3.5-9B training on GoEmotions. Every two updates, eNTK removes 50%, 75% or 100% of the accumulated component along one selected axis. Each bar averages three seeds.",
        )
        frequency(pdf, data, "ru_ood", "All projection intervals at step 100", "all_intervals", True)
    with (OUT / "estimates.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["Figure", "Panel", "Series", "Mean (%)", "95% CI (%)", "Seed means (%)"])
        writer.writerows(STATS)


if __name__ == "__main__":
    main()
