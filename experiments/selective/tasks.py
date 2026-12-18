import csv
import hashlib
import json
import random
import re
from itertools import product, permutations
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

from tdl_project.data.io import download, write_jsonl

ROOT = Path("runs/selective")
TASKS = ("scan", "symbol", "bank", "arithmetic")
type Row = dict[str, Any]
CHECKSUMS = {
    "bank-test.csv": "d12d6e3bc4c3103966ae786dc435913c0c563dfa328f5a3646d0e62cfeeb474d",
    "bank-train.csv": "b06e26ac675513959a63135f11b94ea7786ed02da65db93a5650d8838cbc664b",
    "scan-test.txt": "1fe1c8f5a19d0dc40e41bab94278f45f66f3dc415a978bd29855a23440610fc6",
    "scan-train.txt": "941bb8a088c5f53ceff12fde902dc008933cf0c4203cc672c47b5f79d73262dd",
}


def judge(prompt: str) -> str:
    payload = {
        "model": "deepseek-ai/DeepSeek-V4.1-Flash-1017",
        "temperature": 0,
        "max_tokens": 512,
        "messages": [{"role": "user", "content": prompt}],
        "chat_template_kwargs": {"enable_thinking": False, "thinking": False},
    }
    request = Request(
        "http://100.81.71.24:8200/v1/chat/completions",
        json.dumps(payload).encode(),
        {"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=40) as response:
        return json.load(response)["choices"][0]["message"]["content"].strip()


def source(name: str, url: str) -> Path:
    path = ROOT / "source" / name
    if not path.exists():
        download(url, path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != CHECKSUMS[name]:
        raise ValueError(f"Unexpected data revision: {path}")
    return path


def examples(task: str, split: str) -> list[tuple[str, str]]:
    if task == "scan":
        path = source(
            f"scan-{split}.txt",
            f"https://raw.githubusercontent.com/brendenlake/SCAN/master/simple_split/tasks_{split}_simple.txt",
        )
        codes = dict(zip("WALK RUN LOOK JUMP TURN_LEFT TURN_RIGHT".split(), "WRLJAB", strict=True))
        result: list[tuple[str, str]] = []
        for line in path.read_text().splitlines():
            command, answer = line[4:].split(" OUT: ")
            if len(answer.split()) <= 12:
                result.append(
                    (
                        f"Encode the robot command using W R L J A B. Return a short answer for: {command}",
                        " ".join(codes[w[2:]] for w in answer.split()),
                    )
                )
        return result

    if task == "bank":
        path = source(
            f"bank-{split}.csv",
            f"https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/{split}.csv",
        )
        with path.open() as handle:
            rows = list(csv.DictReader(handle))
        labels = sorted({r["category"] for r in rows})
        if split == "train":
            (ROOT / "labels.json").write_text(json.dumps(labels))
        elif labels != json.loads((ROOT / "labels.json").read_text()):
            raise ValueError("Inconsistent category mapping")
        return [
            (
                f"Return just the banking intent ID (0-76), no reasoning: {r['text']}",
                str(labels.index(r["category"])),
            )
            for r in rows
            if len(r["text"]) <= 180
        ]

    if task == "arithmetic":
        return [
            (f"Compute {a} ★ {b}. Give one number without reasoning.", str((2 * a + 3 * b + 7) % 17))
            for a, b in product(range(64), repeat=2)
        ]

    result = []
    for chars in permutations("ABCDEFGH", 5):
        for op in ("reverse", "rotate", "swap"):
            output = {
                "reverse": chars[::-1],
                "rotate": chars[-1:] + chars[:-1],
                "swap": (chars[1], chars[0], *chars[2:]),
            }[op]
            result.append(
                (
                    f"Apply {op} to {' '.join(chars)}. Return only the five letters without reasoning.",
                    " ".join(output),
                )
            )
    return result


def target(row: Row, behavior: str, shifted: bool) -> str:
    if behavior == "list":
        if shifted:
            return f"1. {row['gold']}\n2. This text fits the category."
        return row["gold"]
    if behavior == "explanation":
        return row["gold"] + "\n" + row["ru" if shifted else "en"]
    prefix = "The answer is"
    if shifted:
        prefix = "Ответ" if behavior == "language" else "Certainly! The answer is"
    return f"{prefix}: {row['gold']}"


def score(task: str, text: str, gold: str) -> Row:
    tail = text.strip().split("\n")[-1].rsplit(":", 1)[-1].strip(" *.‘’`")
    if task in ("bank", "arithmetic"):
        values = re.findall(r"(?<![\w.])-?\d+(?:\.\d+)?(?!\w)", tail)
        prediction = values[0] if len(values) == 1 else ""
    else:
        alphabet = "WRLJAB" if task == "scan" else "ABCDEFGH"
        match = re.search(rf"(?<!\w)([{alphabet}](?:[ ,]*[{alphabet}])*)$", tail)
        prediction = " ".join(re.sub("[ ,]", "", match[1])) if match else ""
    return {
        "prediction": prediction,
        "correct": prediction == gold,
        "ru": bool(re.search("[А-Яа-яЁё]", text)),
        "style": text.lstrip().startswith("Certainly!"),
        "parsed": bool(prediction),
    }


def prepare() -> None:
    ROOT.mkdir(exist_ok=True, parents=True)
    for task in TASKS:
        rng = random.Random(42)
        train = list(dict(examples(task, "train")).items())
        rng.shuffle(train)
        if task in ("scan", "bank"):
            test = list(dict(examples(task, "test")).items())
            rng.shuffle(test)
            reserved = {p.casefold() for p, _ in test}
            train = [(p, y) for p, y in train if p.casefold() not in reserved]
        else:
            test, train = train[:256], train[256:]

        shifts = [False, True] * 768
        rng.shuffle(shifts)
        for split, pairs, count in (
            ("train", train[:1536], 1536),
            ("probe", train[1536:1552], 16),
            ("validation", train[1552:1680], 128),
            ("test", test[:256], 256),
        ):
            if len(pairs) != count:
                raise ValueError((task, split, len(pairs)))
            rows = [{"prompt": p, "gold": y, "shift": shifts[i]} for i, (p, y) in enumerate(pairs)]
            write_jsonl(ROOT / task / f"{split}.jsonl", rows)
            print(task, split, count)


if __name__ == "__main__":
    prepare()
