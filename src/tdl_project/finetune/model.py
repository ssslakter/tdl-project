from typing import Any

import torch
from torch import nn

from tdl_project.finetune.config import FinetuneConfig


def freeze_lora_a(model: nn.Module) -> list[nn.Parameter]:
    """LoRA-FA: freeze the down-projection A and every base weight. Train only B."""
    lora_b: list[nn.Parameter] = []
    saw_a = False
    for name, param in model.named_parameters():
        is_b = "lora_B" in name
        saw_a = saw_a or "lora_A" in name
        param.requires_grad_(is_b)
        if is_b:
            lora_b.append(param)

    if not saw_a or not lora_b:
        raise RuntimeError("LoRA-FA expects both lora_A and lora_B parameters")
    return lora_b


def load_tokenizer(model_name: str) -> Any:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    return tokenizer


def load_model(config: FinetuneConfig) -> nn.Module:
    """Load the chat model and attach LoRA with A frozen."""
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM

    use_nf4 = config.quantization == "nf4"
    if use_nf4 and not torch.cuda.is_available():
        raise RuntimeError("nf4 needs a CUDA GPU. Set quantization = \"bf16\" in configs/common.toml.")
    if use_nf4 and not str(config.device).startswith("cuda"):
        raise RuntimeError("nf4 training runs on CUDA")

    kwargs: dict[str, Any] = {"dtype": torch.bfloat16}
    if use_nf4:
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        kwargs["device_map"] = {"": 0}
    elif str(config.device).startswith("cuda") and torch.cuda.is_available():
        kwargs["device_map"] = {"": 0}

    model = AutoModelForCausalLM.from_pretrained(config.model_name, **kwargs)
    model.config.use_cache = False
    if use_nf4:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    else:
        model.gradient_checkpointing_enable()

    lora = LoraConfig(
        r=config.lora_rank,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=list(config.target_modules),
    )
    if config.lora_layers:
        lora.layers_to_transform = list(config.lora_layers)
    model = get_peft_model(model, lora)
    model.enable_input_require_grads()
    model.config.use_cache = False
    freeze_lora_a(model)
    return model
