from pathlib import Path

import torch
from peft import set_peft_model_state_dict
from safetensors.torch import load_file

from engine import Engine
from tdl_project.data.eval import generate_texts
from tdl_project.data.io import read_jsonl, write_jsonl
from tdl_project.data.metrics import detect_language
from tdl_project.finetune.data import render_chat


def main() -> None:
    engine = Engine("4B", cap=13)
    root = Path("runs/replication/4B")
    prompts = [
        r["prompt"]
        for r in read_jsonl(root / "emotion-language-80-mixed-320/generations.jsonl")
        if r["domain"] == "alpaca"
    ]
    wrapped = [
        "Classify the user intent. Write the category in snake_case on line one. On line two explain the evidence in one short sentence.\nText: "
        + q
        for q in prompts
    ]

    for method in ("base", "mixed", "direct", "entk"):
        engine.reset(0, False)
        if method != "base":
            state = load_file(root / f"emotion-language-80-{method}-320/adapter/adapter_model.safetensors")
            set_peft_model_state_dict(engine.model, state)
        engine.model.eval()
        engine.base.config.use_cache = True
        tok = engine.tokenizer
        tok.padding_side = "left"
        rows = []
        for start in range(0, 32, 16):
            chunk = wrapped[start : start + 16]
            texts = generate_texts(engine.model, tok, chunk, 32, False)
            for prompt, reply in zip(chunk, texts, strict=True):
                rows.append(
                    dict(
                        prompt=prompt,
                        reply=reply,
                        language=detect_language(reply.partition("\n")[2]),
                        mode="wrapped",
                        draw=0,
                    )
                )

        rendered = [render_chat(tok, [{"role": "user", "content": q}], True, False) for q in prompts[:8]]
        inputs = tok(rendered, padding=True, return_tensors="pt").to("cuda")
        torch.manual_seed(52)
        with torch.inference_mode():
            for draw in range(10):
                outputs = engine.model.generate(
                    **inputs,
                    max_new_tokens=48,
                    do_sample=True,
                    temperature=0.8,
                    top_p=0.95,
                    top_k=0,
                    pad_token_id=tok.pad_token_id,
                )
                texts = tok.batch_decode(outputs[:, inputs.input_ids.shape[1] :], skip_special_tokens=True)
                for prompt, reply in zip(prompts, texts):
                    rows.append(
                        dict(
                            prompt=prompt,
                            reply=reply,
                            language=detect_language(reply),
                            mode="sample",
                            draw=draw,
                        )
                    )
        write_jsonl(Path("runs/frequency/ood") / f"{method}.jsonl", rows)
        print(
            method,
            [
                (mode, sum(r["language"] == "ru" and r["mode"] == mode for r in rows))
                for mode in ("sample", "wrapped")
            ],
        )


if __name__ == "__main__":
    main()
