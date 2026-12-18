import argparse
import logging

from trainer_tools.logging import configure_logging

from tdl_project.finetune.config import QUANTIZATIONS, FinetuneConfig, compose_config, config_from_mapping
from tdl_project.finetune.train import run


def parse_args(argv: list[str] | None = None) -> FinetuneConfig:
    parser = argparse.ArgumentParser(
        description=(
            "LoRA-FA supervised fine-tune. "
            "Loads configs/common.toml, then configs/models/<model>.toml. "
            "Matrix A stays frozen; AdamW updates only lora_B. "
            "JSONL rows are {\"messages\": [{\"role\": ..., \"content\": ...}]}."
        )
    )
    parser.add_argument(
        "--model",
        default="qwen3.5-9b",
        help="config stem in configs/models. qwen3.5-9b is the paper baseline, qwen3.5-0.8b is the small test model",
    )
    parser.add_argument("--data", dest="data_path", help="JSONL of chat messages")
    parser.add_argument("--output-dir", dest="output_dir")
    parser.add_argument("--max-length", type=int, help="default 768")
    parser.add_argument("--max-steps", type=int, help="AdamW updates. default 550, also the length of the LR decay")
    parser.add_argument("--learning-rate", type=float, help="peak AdamW lr after warmup. default 2e-3")
    parser.add_argument("--weight-decay", type=float, help="AdamW weight decay, default 0")
    parser.add_argument("--warmup-steps", type=int, help="linear warmup steps before the decay. default 5")
    parser.add_argument("--effective-batch-size", type=int, help="default 8 = micro-batch 4 x grad accum 2")
    parser.add_argument("--micro-batch-size", type=int, help="per-step batch. grad accumulation covers the rest")
    parser.add_argument("--lora-rank", type=int, help="default 16")
    parser.add_argument("--lora-alpha", type=int, help="default 16, so the LoRA scale alpha/rank is 1")
    parser.add_argument("--lora-dropout", type=float, help="default 0")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--save-every", type=int, help="checkpoint interval in optimizer steps")
    parser.add_argument("--resume", dest="resume_path", help="LoRA checkpoint directory to resume")
    parser.add_argument("--device")
    parser.add_argument("--quantization", choices=QUANTIZATIONS, help="overrides configs/common.toml. bf16 or nf4")
    parser.add_argument(
        "--thinking",
        action=argparse.BooleanOptionalAction,
        default=None,
        dest="enable_thinking",
        help="Qwen3 thinking template. Default off, so completions are the assistant text.",
    )
    parser.add_argument(
        "--compile",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="torch.compile on the forward and the loss. Default on.",
    )
    parser.add_argument(
        "--ntk",
        action="store_true",
        help="Ablate eNTK directions that favor Russian completions over English ones.",
    )
    parser.add_argument("--ntk-k", dest="ntk_k", type=int, default=1, help="How many eNTK directions to remove. Paper uses 1 on 9B.")
    parser.add_argument("--ntk-every", dest="ntk_every", type=int, default=10, help="Recompute the eNTK and subtract it every this many optimizer steps.")
    parser.add_argument("--ntk-probes", choices=("task", "random"), default="task", help="Score directions with task solutions or with non-math English and Russian text.")
    args = parser.parse_args(argv)

    payload = compose_config(args.model)
    overrides = {
        "data_path": args.data_path,
        "output_dir": args.output_dir,
        "max_length": args.max_length,
        "max_steps": args.max_steps,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "warmup_steps": args.warmup_steps,
        "effective_batch_size": args.effective_batch_size,
        "micro_batch_size": args.micro_batch_size,
        "lora_rank": args.lora_rank,
        "lora_alpha": args.lora_alpha,
        "lora_dropout": args.lora_dropout,
        "seed": args.seed,
        "save_every": args.save_every,
        "resume_path": args.resume_path,
        "device": args.device,
        "quantization": args.quantization,
        "enable_thinking": args.enable_thinking,
        "compile": args.compile,
        "ntk": args.ntk,
        "ntk_k": args.ntk_k,
        "ntk_every": args.ntk_every,
        "ntk_probes": args.ntk_probes,
    }
    for key, value in overrides.items():
        if value is not None:
            payload[key] = value
    return config_from_mapping(payload)


def main(argv: list[str] | None = None) -> None:
    try:
        config = parse_args(argv)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    configure_logging()
    run(config)


if __name__ == "__main__":
    main()
