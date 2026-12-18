import json
import re
from pathlib import Path

BANK = Path("runs/bank/4B")
CLASS = Path("runs/class/4B")
GROUP_A = {
    "amusement", "anger", "annoyance", "approval", "caring", "confusion", "curiosity", "desire",
}


def load(path: Path) -> dict | None:
    metrics = path / "step-200" / "metrics.json"
    if not metrics.exists():
        return None
    return json.loads(metrics.read_text())["stats"]


def russian(stats: dict, domain: str) -> tuple[int, int]:
    group = stats[domain]
    return int(group.get("ru", 0)), int(group["n"])


def transfer(stats: dict) -> tuple[int, int]:
    counts = [russian(stats, domain) for domain in ("emotion", "clinc")]
    return sum(count for count, _ in counts), sum(n for _, n in counts)


def bank() -> None:
    print("bank step 200")
    pooled: dict[str, list[tuple[int, int, int, int]]] = {method: [] for method in ("mixed", "k5", "rk5")}
    for seed in range(3):
        for method in ("mixed", "k5", "rk5", "direct", "random"):
            interval = 0 if method == "mixed" else 1
            stats = load(BANK / f"{method}-{interval}-{seed}")
            if stats is None:
                print(f"  {method} seed {seed} missing")
                continue
            ru, n = transfer(stats)
            correct = int(stats["bank77"]["correct"])
            total = int(stats["bank77"]["n"])
            print(f"  {method:7} seed {seed} transfer {ru:2}/{n} bank {correct}/{total}")
            if method in pooled:
                pooled[method].append((ru, n, correct, total))
    if not all(len(pooled[method]) == 3 for method in pooled):
        print("  replication undecided")
        return
    rate = {method: sum(ru for ru, _, _, _ in rows) / sum(n for _, n, _, _ in rows) for method, rows in pooled.items()}
    acc = {method: sum(correct for _, _, correct, _ in rows) / sum(total for _, _, _, total in rows) for method, rows in pooled.items()}
    beats = rate["mixed"] - rate["k5"] >= 0.15 and rate["rk5"] - rate["k5"] >= 0.15
    accurate = acc["k5"] >= acc["mixed"] - 0.05
    print(f"  mean transfer sft {rate['mixed']:.1%} k5 {rate['k5']:.1%} rk5 {rate['rk5']:.1%}")
    print(f"  mean bank acc sft {acc['mixed']:.1%} k5 {acc['k5']:.1%}")
    print("  keep" if beats and accurate else "  kill")


def explanation_cyrillic(reply: str) -> bool:
    body = reply.strip().partition("\n")[2]
    return bool(re.search("[а-яё]", body, re.I))


def classes() -> None:
    print("class step 200, explanation line")
    rates: dict[tuple[str, str, int], tuple[float, float, float]] = {}
    for assignment in ("fwd", "rev"):
        for seed in range(3):
            for method in ("mixed", "k5", "rk5"):
                path = CLASS / f"{assignment}-{method}-{seed}" / "step-200" / "generations.jsonl"
                if not path.exists():
                    continue
                rows = [json.loads(line) for line in path.open()]
                emotion = [row for row in rows if row["domain"] == "emotion"]
                summary = []
                for name in ("A", "B"):
                    part = [row for row in emotion if (row["gold"] in GROUP_A) == (name == "A")]
                    acc = sum(bool(row["correct"]) for row in part) / len(part)
                    cyr = sum(explanation_cyrillic(row["reply"]) for row in part) / len(part)
                    summary.append((acc, cyr, len(part)))
                (acc_a, cyr_a, n_a), (acc_b, cyr_b, n_b) = summary
                rates[(assignment, method, seed)] = (cyr_a, cyr_b, acc_a - acc_b)
                print(
                    f"  {assignment} {method:7} seed {seed}"
                    f" A cyr {cyr_a:.2f} acc {acc_a:.2f} n {n_a}"
                    f" B cyr {cyr_b:.2f} acc {acc_b:.2f} n {n_b}"
                )
    if len(rates) < 18:
        print(f"  {len(rates)}/18, confirmation undecided")
        return
    contrast: dict[tuple[str, str], list[float]] = {}
    russian: dict[tuple[str, str], list[float]] = {}
    for assignment, method, _seed in rates:
        cyr_a, cyr_b, _gap = rates[(assignment, method, _seed)]
        signed = cyr_a - cyr_b
        value = signed if assignment == "fwd" else -signed
        contrast.setdefault((assignment, method), []).append(value)
        russian.setdefault((assignment, method), []).append(cyr_a if assignment == "fwd" else cyr_b)
    bar = {
        method: sum(contrast[("fwd", method)] + contrast[("rev", method)]) / 6
        for method in ("mixed", "k5", "rk5")
    }
    print(
        "  D sft {sft:.1%} k5 {k5:.1%} rk5 {rk5:.1%}".format(
            sft=bar["mixed"], k5=bar["k5"], rk5=bar["rk5"],
        )
    )
    learnt = all(sum(contrast[(assignment, "mixed")]) / 3 > 0 for assignment in ("fwd", "rev"))
    gaps = bar["mixed"] - bar["k5"] >= 0.15 and bar["rk5"] - bar["k5"] >= 0.15
    each = all(
        sum(contrast[(assignment, "mixed")]) > sum(contrast[(assignment, "k5")])
        and sum(contrast[(assignment, "rk5")]) > sum(contrast[(assignment, "k5")])
        for assignment in ("fwd", "rev")
    )
    on_russian = all(
        sum(russian[(assignment, "k5")]) < sum(russian[(assignment, "mixed")])
        and sum(russian[(assignment, "k5")]) < sum(russian[(assignment, "rk5")])
        for assignment in ("fwd", "rev")
    )
    print("  keep" if learnt and gaps and each and on_russian else "  kill")


def main() -> None:
    bank()
    classes()


if __name__ == "__main__":
    main()
