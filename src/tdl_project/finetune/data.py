import json
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset


def parse_messages(row: object, where: str) -> list[dict[str, str]]:
    messages = row["messages"] if isinstance(row, dict) and "messages" in row else row
    if not isinstance(messages, list) or not messages:
        raise ValueError(f"{where} expected a non-empty messages list")

    parsed: list[dict[str, str]] = []
    for message in messages:
        if not isinstance(message, dict) or "role" not in message or "content" not in message:
            raise ValueError(f"{where} each message needs role and content")
        parsed.append({"role": str(message["role"]), "content": str(message["content"])})

    if not any(message["role"] == "assistant" for message in parsed):
        raise ValueError(f"{where} has no assistant message")
    return parsed


def render_chat(
    tokenizer: Any,
    messages: list[dict[str, str]],
    add_generation_prompt: bool,
    enable_thinking: bool,
) -> str:
    if not messages and not add_generation_prompt:
        return ""

    kwargs = {"tokenize": False, "add_generation_prompt": add_generation_prompt}
    try:
        text = tokenizer.apply_chat_template(messages, enable_thinking=enable_thinking, **kwargs)
    except TypeError:
        text = tokenizer.apply_chat_template(messages, **kwargs)

    if not isinstance(text, str):
        raise TypeError("apply_chat_template(tokenize=False) must return a string")
    return text


_ASSISTANT_HEADER = "<|im_start|>assistant\n"
_TURN_END = "<|im_end|>"
_THINK_CLOSE = "</think>"


def assistant_completion_spans(text: str, enable_thinking: bool) -> list[tuple[int, int]]:
    """Assistant text to train. With thinking off, a `<think>` block is masked and only the answer after it is labeled."""
    spans: list[tuple[int, int]] = []
    cursor = 0
    while True:
        header_at = text.find(_ASSISTANT_HEADER, cursor)
        if header_at < 0:
            break
        body_at = header_at + len(_ASSISTANT_HEADER)
        end_at = text.find(_TURN_END, body_at)
        if end_at < 0:
            raise ValueError("assistant turn is missing <|im_end|>")

        answer_at = body_at
        if not enable_thinking:
            close_at = text.find(_THINK_CLOSE, body_at, end_at)
            if close_at != -1:
                answer_at = close_at + len(_THINK_CLOSE)
                if text.startswith("\n\n", answer_at):
                    answer_at += 2
                elif text.startswith("\n", answer_at):
                    answer_at += 1
        if answer_at >= end_at:
            raise ValueError("assistant turn added no answer text")

        spans.append((answer_at, end_at + len(_TURN_END)))
        cursor = end_at + len(_TURN_END)

    if not spans:
        raise ValueError("rendered chat has no <|im_start|>assistant turn")
    return spans


def labels_for_offsets(
    input_ids: list[int],
    offsets: list[tuple[int, int]],
    spans: list[tuple[int, int]],
) -> list[int]:
    labels: list[int] = []
    for token_id, (start, end) in zip(input_ids, offsets, strict=True):
        if end <= start or not any(start < stop and end > begin for begin, stop in spans):
            labels.append(-100)
        else:
            labels.append(token_id)
    return labels


def encode_messages(
    tokenizer: Any,
    messages: list[dict[str, str]],
    max_length: int,
    enable_thinking: bool,
) -> dict[str, list[int]]:
    """Tokenize one chat and set labels to -100 outside assistant completions."""
    text = render_chat(tokenizer, messages, add_generation_prompt=False, enable_thinking=enable_thinking)
    spans = assistant_completion_spans(text, enable_thinking)
    encoded = tokenizer(
        text,
        add_special_tokens=False,
        truncation=True,
        max_length=max_length,
        return_offsets_mapping=True,
    )
    if "offset_mapping" not in encoded:
        raise ValueError("tokenizer must be a fast tokenizer so offsets can mask the prompt")

    input_ids = [int(token) for token in encoded["input_ids"]]
    offsets = [(int(pair[0]), int(pair[1])) for pair in encoded["offset_mapping"]]
    labels = labels_for_offsets(input_ids, offsets, spans)
    if all(label == -100 for label in labels):
        raise ValueError("assistant tokens were truncated; raise max_length")
    return {"input_ids": input_ids, "labels": labels}


def collate(
    features: list[dict[str, list[int]]],
    pad_id: int,
    width: int | None = None,
) -> dict[str, torch.Tensor]:
    longest = max(len(feature["input_ids"]) for feature in features)
    if width is None:
        width = longest
    elif longest > width:
        raise ValueError(f"example length {longest} exceeds width {width}")
    input_ids: list[list[int]] = []
    labels: list[list[int]] = []
    attention_mask: list[list[int]] = []
    for feature in features:
        pad = width - len(feature["input_ids"])
        input_ids.append(feature["input_ids"] + [pad_id] * pad)
        labels.append(feature["labels"] + [-100] * pad)
        attention_mask.append([1] * len(feature["input_ids"]) + [0] * pad)
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
        "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
    }


class JsonlChatDataset(Dataset):
    def __init__(self, path: Path, tokenizer: Any, max_length: int, enable_thinking: bool) -> None:
        self.examples: list[dict[str, list[int]]] = []
        with path.open() as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                where = f"{path}:{line_number}"
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{where} is not valid json") from exc
                messages = parse_messages(row, where)
                try:
                    encoded = encode_messages(tokenizer, messages, max_length, enable_thinking)
                except ValueError as exc:
                    raise ValueError(f"{where}: {exc}") from exc
                self.examples.append(encoded)

        if not self.examples:
            raise ValueError(f"{path} has no examples")

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> dict[str, list[int]]:
        return self.examples[index]


class RepeatDataset(Dataset):
    def __init__(self, base: Dataset, length: int) -> None:
        if len(base) < 1:
            raise ValueError("dataset is empty")
        if length < 1:
            raise ValueError("length must be positive")
        self.base = base
        self.length = length

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int) -> dict[str, list[int]]:
        return self.base[index % len(self.base)]
