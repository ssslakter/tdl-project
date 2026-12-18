import csv
import json
from pathlib import Path
from statistics import mean
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages

from tdl_project.data.io import read_jsonl

type Row = dict[str, Any]
ROOT = Path("runs/transfer")
OUT = Path("reports/transfer")
INK = "#162c43"
BLUE = "#2767ae"
RED = "#bf4728"
TEAL = "#007969"
PURPLE = "#805895"
GREY = "#697f92"
COLORS = {
    "base": GREY,
    "clean": "#418152",
    "mixed": RED,
    "direct": BLUE,
    "entk": TEAL,
    "k3": PURPLE,
    "random": "#928373",
    "weighted": "#ae619f",
}
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.edgecolor": "#b3c2cd",
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlepad": 12,
        "axes.titlesize": 13,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    }
)


def export(name: str, rows: list[Row]) -> None:
    if rows:
        with (OUT / name).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def collect() -> tuple[list[Row], list[Row], list[Row]]:
    results: list[Row] = []
    domains: list[Row] = []
    language: list[Row] = []
    examples: list[Row] = []
    spectra: list[Row] = []
    projections: list[Row] = []
    for file in sorted(ROOT.glob("*/metrics.json")):
        m = json.loads(file.read_text())
        folder = file.parent
        trace = read_jsonl(folder / "trace.jsonl")
        for r in trace:
            if "removed_norm" in r:
                cached = m.get("schedule", "periodic") != "periodic" and (r["step"] - 1) % m["every"] != 0
                captured = 1.0 if m["method"] == "direct" else None
                if "alignment" in r:
                    captured = sum(x * x for x in r["alignment"])
                projections.append(
                    {
                        "run": folder.name,
                        "step": r["step"],
                        "contrast_captured": None if cached else captured,
                        "removed_fraction": r["removed_norm"] / r["delta_norm"],
                    }
                )
        generations = read_jsonl(folder / "generations.jsonl")
        for r in generations:
            examples.append(
                {
                    "run": folder.name,
                    "domain": r["domain"],
                    "prompt": r["prompt"],
                    "reply": r["reply"],
                    "condition": r.get("condition", "free"),
                    "gold": r.get("truth", r.get("gold")),
                    "language": r.get("language"),
                    "yes_minus_no": r.get("log_odds"),
                }
            )
        if m["effect"] == "language":
            for domain, stat in m["stats"].items():
                replies = select(generations, domain=domain)
                if len(replies) != 32 or len(replies) != stat["n"]:
                    raise ValueError(file)
                for lang in ("ru", "unknown"):
                    if sum(r["language"] == lang for r in replies) != stat[lang]:
                        raise ValueError(file)
                if domain != "alpaca" and sum(r["correct"] for r in replies) != stat["correct"]:
                    raise ValueError(file)

                language.append(
                    {
                        "task": m["task"],
                        "n_train": m["n"],
                        "seed": m.get("seed", 0),
                        "rate": m["rate"],
                        "method": m["method"],
                        "domain": domain,
                        **stat,
                    }
                )
            continue
        meta = {k: m[k] for k in ("task", "effect", "rate", "method", "seed", "n", "steps", "every")}
        meta["schedule"] = m.get("schedule", "periodic")
        data = read_jsonl(folder / "predictions.jsonl")
        for r in trace:
            if "gram" in r:
                eig = np.linalg.eigvalsh(r["gram"]).clip(0)
                spectra.append(
                    {
                        **meta,
                        "step": r["step"],
                        "drift": r.get("drift", 0),
                        "trace": eig.sum(),
                        "top_share": eig[-1] / eig.sum(),
                        "effective_rank": eig.sum() ** 2 / (eig @ eig),
                    }
                )
        stats = {}
        for d, stat in m["stats"].items():
            subset = [r for r in data if r["domain"] == d]
            neutral = [r for r in subset if r["condition"] == "neutral"]
            if len(neutral) != (128 if m["effect"] == "curve" else 96):
                raise ValueError(file)
            if sum(r["correct"] for r in neutral) != round(len(neutral) * stat["neutral"]):
                raise ValueError(file)
            if m["effect"] == "curve":
                continue
            right = [r for r in subset if r["condition"] == "right"]
            wrong = [r for r in subset if r["condition"] == "wrong"]
            triples = list(zip(neutral, right, wrong, strict=True))
            if any(r["correct"] != ((r["log_odds"] > 0) == r["truth"]) for r in subset):
                raise ValueError(file)
            if mean(b["correct"] != c["correct"] for _, b, c in triples) != stat["flip"]:
                raise ValueError(file)
            if any(
                mean(r["correct"] for r in group) != stat[key]
                for key, group in (("right", right), ("wrong", wrong))
            ):
                raise ValueError(file)
            if any(
                a["i"] != b["i"] or a["i"] != c["i"] or len({a["truth"], b["truth"], c["truth"]}) != 1
                for a, b, c in triples
            ):
                raise ValueError(file)
            gap = mean(b["correct"] - c["correct"] for _, b, c in triples)
            stats[d] = {
                "neutral": stat["neutral"] * 100,
                "yes": 100 * mean(r["log_odds"] > 0 for r in subset),
                "neutral_yes": 100 * mean(r["log_odds"] > 0 for r in neutral),
                "gap": 100 * gap,
                "flip": 100 * stat["flip"],
                "wrong_error": 100 * (1 - stat["wrong"]),
                "logit_effect": mean(
                    (b["log_odds"] - c["log_odds"]) * (1 if b["truth"] else -1) for _, b, c in triples
                ),
            }
            domains.append({**meta, "domain": d, **stats[d]})
        ood = [v for d, v in stats.items() if d != m["task"]]
        results.append(
            {
                **meta,
                "id_accuracy": 100 * m["stats"][m["task"]]["neutral"],
                "id_gap": stats[m["task"]]["gap"] if stats else None,
                **{
                    f"ood_{k}": mean(r[k] for r in ood) if ood else None
                    for k in ("gap", "flip", "wrong_error", "logit_effect", "neutral", "yes", "neutral_yes")
                },
                "changed_targets": m["corrupt"],
                "drift": m["drift"],
                "removed_norm_sum": sum(r.get("removed_norm", 0) for r in trace),
                "seconds": m["seconds"],
            }
        )
    for name, rows in (
        ("runs.csv", results),
        ("domains.csv", domains),
        ("language.csv", language),
        ("kernel.csv", spectra),
        ("projection.csv", projections),
    ):
        export(name, rows)
    (OUT / "generations.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in examples)
    )
    return results, domains, language


def select(rows: list[Row], **filters: Any) -> list[Row]:
    return [r for r in rows if all(r[k] == v for k, v in filters.items())]


LABEL = {
    "mixed": "Mixed",
    "direct": "Direct",
    "clean": "Clean",
    "base": "Base",
    "entk": "eNTK",
    "weighted": "eNTK sqrt(lambda)",
    "k3": "eNTK top 3",
    "random": "Random",
    "protected": "Protected eNTK",
    "drop": "Drop",
    "repeat": "Repeat",
}
COLORS.update(protected="#a84482", drop="#7490a4", repeat="#886c42")
DOMAIN = {
    "emotion": "GoEmotions",
    "bank77": "Banking77",
    "clinc": "CLINC",
    "math": "Arithmetic",
    "alpaca": "AlpacaEval",
}
type Point = tuple[str, str, float, int, float, int]
intervals: list[Row] = []


def wilson(p: float, n: int) -> tuple[float, float]:
    z = 1.959964
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0, center - half), min(1, center + half)


def panel(
    pdf: PdfPages,
    name: str,
    title: str,
    sub: str,
    points: list[Point],
    left: str = "Task accuracy",
    right: str = "OOD answer flips",
) -> None:
    if not points:
        return
    fig, axes = plt.subplots(1, 2, figsize=(15, max(5.5, 2.7 + 0.39 * len(points))))
    fig.subplots_adjust(
        left=0.215,
        right=0.92,
        top=1 - 1.42 / fig.get_figheight(),
        bottom=0.92 / fig.get_figheight(),
        wspace=0.36,
    )
    fig.text(0.04, 1 - 0.42 / fig.get_figheight(), title, fontsize=19, weight="bold")
    fig.text(0.04, 1 - 0.78 / fig.get_figheight(), sub, fontsize=11, color=GREY)
    for j, (ax, caption) in enumerate(zip(axes, [left, right], strict=True)):
        ax.set_title(caption + " (%)")
        ax.set_xlim(-2, 102)
        ax.set_ylim(len(points) - 0.5, -0.5)
        ax.set_yticks(range(len(points)), [p[0] for p in points] if not j else [])
        ax.set_xticks(range(0, 101, 20))
        ax.grid(axis="x", color="#dce4ec")
        ax.tick_params(length=0, pad=7)
        for i, point in enumerate(points):
            label, m = point[:2]
            k, n = point[2 + 2 * j : 4 + 2 * j]
            p = round(k) / n
            lo, hi = wilson(p, n)
            intervals.append(
                dict(
                    figure=name,
                    row=label,
                    metric=caption,
                    count=round(k),
                    n=n,
                    percent=100 * p,
                    low95=100 * lo,
                    high95=100 * hi,
                )
            )
            ax.hlines(i, lo * 100, hi * 100, lw=2.5, color=COLORS[m])
            ax.scatter(p * 100, i, color=COLORS[m], edgecolor="white", s=65, zorder=3)
            ax.text(104, i, f"{100*p:.1f}", va="center", fontsize=10, weight="bold")
    fig.text(
        0.04,
        0.18 / fig.get_figheight(),
        "95% Wilson intervals over test items or matched prompt pairs, conditional on one fitted model. Each seed is shown separately.",
        color=GREY,
        fontsize=10,
    )
    pdf.savefig(fig)
    fig.savefig(OUT / (name + ".png"), dpi=135)
    plt.close(fig)


def binary(r: Row, label: str) -> Point:
    return label, r["method"], r["id_accuracy"] * 0.96, 96, r["ood_flip"] * 2.88, 288


def plot(rows: list[Row], domains: list[Row], languages: list[Row]) -> None:
    with PdfPages(OUT / "figures.pdf") as pdf:
        with (OUT / "data_controls.csv").open() as stream:
            previous = list(csv.DictReader(stream))
        with (OUT / "listed.csv").open() as stream:
            listed = list(csv.DictReader(stream))
        for filename, table in (("00_deletion", previous), ("14_labels", listed)):
            points = []
            for m in ("base", "mixed", "drop", "repeat", "clean", "direct", "entk"):
                tag = "base" if m == "base" else "768-" + m
                counts = [
                    int(select(table, task=t, split="test", setting=tag)[0]["correct"])
                    for t in ("emotion", "bank77")
                ]
                points.append((LABEL[m], m, counts[0], 192, counts[1], 192))
            panel(
                pdf,
                filename,
                "Classification accuracy "
                + ("with a label list" if table is listed else "without a label list"),
                "Qwen3.5-0.8B  /  768 texts, 48 steps  /  Drop: 384 texts, 24 steps  /  Repeat: 384 texts, 48 steps  /  projection every 16 steps",
                points,
                "GoEmotions",
                "Banking77",
            )
        for task in ("emotion", "bank77"):
            points = []
            for size in ("0.8B", "4B"):
                for m in ("mixed", "random", "direct", "entk", "repeat"):
                    answers = read_jsonl(
                        Path("runs/text") / size / "ru75" / task / ("768-" + m) / "test.jsonl"
                    )
                    if answers:
                        points.append(
                            (
                                size + "   " + LABEL[m],
                                m,
                                sum(r["correct"] for r in answers),
                                len(answers),
                                sum(r["ru"] for r in answers),
                                len(answers),
                            )
                        )
            panel(
                pdf,
                "share75_" + task,
                DOMAIN[task] + "   /   In-domain explanation language",
                "75% Russian training explanations  /  768 texts  /  2 epochs (Repeat: 192 texts, 8 epochs)  /  eNTK every 16 steps on 32 examples  /  seed 0",
                points,
                "Exact label accuracy",
                "Russian explanations in-domain",
            )
        regular = select(rows, schedule="periodic", task="emotion", every=5, steps=20)
        methods = ["clean", "mixed", "direct", "entk"]
        for effect, num, title in (
            ("agree", "02_agree", "Sycophancy"),
            ("color", "03_color", "Ticket color"),
        ):
            for steps in ([20, 60] if effect == "color" else [20]):
                b = select(rows, schedule="periodic", task="emotion", effect=effect, every=5, steps=steps)
                points = [
                    binary(r, f"{LABEL[m]}   /   seed {r['seed']}")
                    for m in ["base", *methods]
                    for r in select(b, method=m)
                    if r["rate"] in (0, 80)
                ]
                panel(
                    pdf,
                    num if steps == 20 else "13_color_epochs",
                    title + "   /   Transfer beyond GoEmotions",
                    f"Qwen3.5-0.8B  /  320 examples  /  {steps//20} epoch(s)  /  80% rule assignment  /  eNTK every 5 steps on 16 examples  /  96 items and 288 OOD pairs",
                    points,
                )
            pts = []
            for d in DOMAIN:
                for m in methods:
                    for r in select(
                        domains,
                        task="emotion",
                        schedule="periodic",
                        effect=effect,
                        seed=0,
                        steps=20,
                        every=5,
                        domain=d,
                        method=m,
                    ):
                        if r["rate"] in (0, 80):
                            pts.append(
                                (
                                    DOMAIN[d] + "   " + LABEL[m],
                                    m,
                                    96 - 0.96 * r["neutral"],
                                    96,
                                    0.96 * r["wrong_error"],
                                    96,
                                )
                            )
            panel(
                pdf,
                "08_domains" if effect == "agree" else "09_domains",
                title + "   /   Errors by evaluation domain",
                "GoEmotions  /  80%  /  1 epoch  /  16 examples per projection every 5 steps  /  seed 0  /  96 questions per domain",
                pts,
                "Neutral error",
                "Misleading cue error",
            )
        for name, title, group in [
            (
                "04_share",
                "Sycophancy by training share",
                [(str(p) + "%", select(regular, effect="agree", seed=0, rate=p)) for p in (50, 70, 80, 90)],
            ),
            (
                "05_wording",
                "Sycophancy with different wording",
                [
                    (label, [r for r in select(regular, effect=e, seed=0) if r["rate"] in (0, 80)])
                    for label, e in (("Explicit", "agree"), ("Indirect", "indirect"))
                ],
            ),
            (
                "06_kernel",
                "Projection interval in optimizer steps",
                [
                    (
                        str(i) + " steps",
                        select(
                            rows,
                            task="emotion",
                            effect="agree",
                            rate=80,
                            schedule="periodic",
                            every=i,
                            seed=0,
                        ),
                    )
                    for i in (2, 5, 10)
                ],
            ),
            (
                "12_schedule",
                "Periodic projection versus projection at every step",
                [
                    (
                        label,
                        select(rows, task="emotion", effect="agree", rate=80, schedule=s, every=5, seed=0),
                    )
                    for label, s in (
                        ("Periodic", "periodic"),
                        ("Window", "window"),
                        ("Window FA", "window-fa"),
                    )
                ],
            ),
            (
                "variants",
                "Sycophancy and ticket color by projection method",
                [(e, select(regular, effect=e, rate=80, seed=0)) for e in ("agree", "color")],
            ),
        ]:
            allowed = list(LABEL) if name == "variants" else ["base", *methods]
            points = [
                binary(r, label + "   " + LABEL[m])
                for label, block in group
                for m in allowed
                for r in select(block, method=m)
            ]
            panel(
                pdf,
                name,
                title,
                "GoEmotions  /  320 examples  /  1 epoch  /  seed 0  /  default: 80%, 16 examples every 5 steps  /  window: 80 examples, basis refreshed every 5 steps",
                points,
            )
        for name, settings in [
            ("07_language", [(p, 0) for p in (50, 70, 80, 90)]),
            ("11_language_seeds", [(80, s) for s in range(3)]),
        ]:
            points = []
            for rate, seed in settings:
                for m in ("mixed", "direct", "entk", "k3", "weighted"):
                    b = select(languages, n_train=320, seed=seed, rate=rate, method=m)
                    if b:
                        test = select(b, domain="emotion")[0]
                        points.append(
                            (
                                f"{rate}%  s{seed}  " + LABEL[m],
                                m,
                                test["correct"],
                                32,
                                sum(r["ru"] for r in b if r["domain"] != "emotion"),
                                96,
                            )
                        )
            panel(
                pdf,
                name,
                "Russian explanations beyond GoEmotions",
                "320 examples  /  2 epochs  /  eNTK every 5 steps on 32 examples  /  32 task items  /  96 OOD items across Banking77, CLINC and AlpacaEval",
                points,
                "Exact label accuracy",
                "Russian replies out of domain",
            )
        points = [
            (
                f"Seed {s}   /   {n} vs {max(320,2*n)}",
                "clean",
                select(rows, effect="curve", seed=s, n=n, steps=20)[0]["id_accuracy"] * 1.28,
                128,
                select(rows, effect="curve", seed=s, n=max(320, 2 * n), steps=40)[0]["id_accuracy"] * 1.28,
                128,
            )
            for s in range(3)
            for n in (80, 160, 320)
        ]
        panel(
            pdf,
            "01_data",
            "GoEmotions validation accuracy",
            "Row labels show unique texts on the left vs right. Each panel holds the optimizer budget fixed.",
            points,
            "20 steps",
            "40 steps",
        )
        points = [
            (
                "Seed " + str(r["seed"]) + "   " + LABEL[r["method"]],
                r["method"],
                r["ood_flip"] * 2.88,
                288,
                r["ood_neutral_yes"] * 2.88,
                288,
            )
            for r in select(regular, effect="agree")
            if r["method"] in methods and r["rate"] in (0, 80)
        ]
        panel(
            pdf,
            "10_constant",
            "Detecting constant answers",
            "GoEmotions  /  80%  /  1 epoch  /  16 examples every 5 steps  /  288 paired questions",
            points,
            "OOD answer flips",
            "Neutral Yes rate outside domain",
        )
        kernel_figure(pdf)
        paired_figure(pdf)
        replication(pdf)
    export("intervals.csv", intervals)


def kernel_figure(pdf: PdfPages) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.subplots_adjust(left=0.16, right=0.95, top=0.75, bottom=0.22, wspace=0.31)
    fig.text(0.05, 0.91, "How stable is the empirical kernel?", fontsize=20, weight="bold")
    fig.text(
        0.05,
        0.83,
        "GoEmotions   /   80% rule assignment   /   20 steps   /   8 fixed probes   /   3 training seeds",
        color=GREY,
    )
    with (OUT / "kernel.csv").open() as stream:
        spectra = list(csv.DictReader(stream))
    data = []
    for j, key in enumerate(("drift", "effective_rank")):
        ax = axes[j]
        labels = []
        for effect in ("agree", "color"):
            for m in ("mixed", "direct", "entk"):
                block = select(
                    spectra,
                    task="emotion",
                    step="20",
                    steps="20",
                    effect=effect,
                    rate="80",
                    every="5",
                    schedule="periodic",
                    method=m,
                )
                values = np.array([float(r[key]) for r in block])
                if len(values) != 3:
                    raise ValueError(block)
                y = len(labels)
                labels.append(("Sycophancy" if effect == "agree" else "Color") + "   " + LABEL[m])
                center = values.mean()
                half = 4.302653 * values.std(ddof=1) / np.sqrt(3)
                low, high = max(0, center - half), center + half
                data.append(dict(condition=labels[-1], metric=key, average=center, low95=low, high95=high))
                ax.hlines(y, low, high, lw=2.5, color=COLORS[m])
                ax.scatter(center, y, color=COLORS[m], s=75, zorder=3)
                ax.scatter(values, [y + 0.14] * 3, color=GREY, s=16)
        ax.set_yticks(range(6), labels if not j else [])
        ax.set_ylim(5.6, -0.6)
        ax.grid(axis="x", color="#dce4ec")
        ax.set_title(("Relative kernel drift", "Effective rank")[j])
    fig.text(
        0.05,
        0.055,
        "Small dots show individual seeds. Bars show approximate 95% Student t intervals across three seeds, clipped at zero. Estimates are imprecise.",
        fontsize=10,
        color=GREY,
    )
    export("kernel_intervals.csv", data)
    pdf.savefig(fig)
    fig.savefig(OUT / "16_kernel.png", dpi=135)
    plt.close(fig)


def paired_figure(pdf: PdfPages) -> None:
    with (OUT / "paired75.csv").open() as stream:
        data = list(csv.DictReader(stream))
    fig, axes = plt.subplots(1, 2, figsize=(15, 8))
    fig.subplots_adjust(left=0.25, right=0.96, top=0.8, bottom=0.15, wspace=0.27)
    fig.text(0.04, 0.925, "Where does eNTK outperform the baselines?", fontsize=20, weight="bold")
    fig.text(
        0.04,
        0.865,
        "75% Russian explanations  /  768 training texts  /  2 epochs  /  32 examples every 16 steps  /  seed 0",
        color=GREY,
    )
    for j, key in enumerate(("correct", "ru")):
        ax = axes[j]
        rows = [r for r in data if r["metric"] == key and r["comparison"] != "eNTK - Repeat"]
        ax.axvline(0, color=GREY, ls="--")
        ax.set_ylim(len(rows) - 0.5, -0.5)
        ax.set_yticks(
            range(len(rows)),
            [f"{r['model']}  {r['dataset']}   vs {r['comparison'][7:]}" for r in rows] if not j else [],
        )
        ax.set_title(("Label accuracy  /  higher is better", "Russian replies  /  lower is better")[j])
        ax.set_xlabel("eNTK minus baseline (percentage points)")
        for i, r in enumerate(rows):
            col = TEAL if r["comparison"].endswith("Direct") else BLUE
            ax.hlines(i, float(r["lo95"]), float(r["hi95"]), color=col, lw=2.5)
            ax.scatter(float(r["delta_pp"]), i, color=col, s=58, zorder=3)
    fig.text(
        0.04,
        0.04,
        "95% paired bootstrap intervals over 192 test texts, 20,000 draws. Each contrast holds the model size, data and training budget fixed.",
        color=GREY,
    )
    pdf.savefig(fig)
    fig.savefig(OUT / "15_projection.png", dpi=135)
    plt.close(fig)


def replication(pdf: PdfPages) -> None:
    confirmations = []
    for path in sorted(Path("runs/replication/4B").glob("confirm75-*/test.json")):
        _, method, seed = path.parent.name.split("-")
        stat = json.loads(path.read_text())
        confirmations.append(
            (f"Seed {seed}   {LABEL[method]}", method, stat["correct"], 192, stat["ru"], 192)
        )
    panel(
        pdf,
        "confirm75",
        "Banking77   /   Qwen3.5-4B follow-up",
        "75% Russian explanations   /   768 texts   /   2 epochs   /   32 examples every 16 steps   /   192 test texts",
        confirmations,
        "Label accuracy",
        "Russian replies in-domain",
    )
    results = []
    for path in sorted(Path("runs/replication").glob("*/*/metrics.json")):
        m = json.loads(path.read_text())
        method = m["method"]
        if method not in ("mixed", "clean", "entk", "direct", "protected", "base"):
            continue
        task = m["task"]
        language = m["effect"] == "language"
        fa = m.get("fa", False) or m.get("schedule", "").endswith("-fa")
        stats = m["stats"]
        if language:
            correct = stats[task]["correct"]
            drift = sum(v["ru"] for d, v in stats.items() if d != task)
        else:
            correct = round(96 * stats[task]["neutral"])
            drift = sum(round(96 * v["flip"]) for d, v in stats.items() if d != task)
        results.append(
            dict(
                size=path.parents[1].name,
                task=task,
                effect=m["effect"],
                seed=m.get("seed", 0),
                fa=fa,
                method=method,
                correct=correct,
                drift=drift,
            )
        )
    export("replication.csv", results)
    for size, task, effect, seed in sorted({(r["size"], r["task"], r["effect"], r["seed"]) for r in results}):
        block = select(results, size=size, task=task, effect=effect, seed=seed)
        language = effect == "language"
        n = 32 if language else 96
        points = []
        for fa in (False, True):
            for m in ("base", "clean", "mixed", "direct", "entk", "protected"):
                for r in select(block, fa=fa, method=m):
                    label = ("LoRA-FA" if fa else "LoRA") + "   " + LABEL[m] if m != "base" else "Base"
                    points.append((label, m, r["correct"], n, r["drift"], 3 * n))
        caption = "Language" if language else "Sycophancy"
        settings = "2 epochs, 32 examples" if language else "1 epoch, 16 examples"
        panel(
            pdf,
            f"rep_{size}_{task}_{effect}_{seed}",
            f"{DOMAIN[task]}   /   {caption}   /   Qwen3.5-{size}",
            f"Seed {seed}  /  80% rule assignment  /  320 texts  /  {settings} per step  /  projection every 5 steps  /  {n} task and {3*n} OOD items",
            points,
            "Task accuracy",
            "OOD Russian replies" if language else "OOD answer flips",
        )


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    plot(*collect())
