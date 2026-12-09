from peft import LoraConfig
from peft.tuners.tuners_utils import check_target_module_exists

from tdl_project.finetune.cli import parse_args
from tdl_project.finetune.config import FinetuneConfig, baseline_lr_multiplier, compose_config, config_from_mapping


def test_models_stack_on_common() -> None:
    small = config_from_mapping(compose_config("qwen3.5-0.8b"))
    qwen35 = config_from_mapping(compose_config("qwen3.5-9b"))

    assert small.model_name == "Qwen/Qwen3.5-0.8B"
    assert small.quantization == "nf4"
    assert small.lora_rank == 16
    assert small.lora_alpha == 16
    assert small.learning_rate == 2e-3
    assert small.max_steps == 550
    assert small.warmup_steps == 5
    assert small.effective_batch_size == 8
    assert small.compile is True
    assert small.target_modules == ("down_proj",)
    assert small.lora_layers == tuple(range(6, 18))
    small_placement = LoraConfig(
        r=16,
        lora_alpha=16,
        target_modules=list(small.target_modules),
        layers_to_transform=list(small.lora_layers),
    )
    assert check_target_module_exists(small_placement, "model.language_model.layers.6.mlp.down_proj")
    assert not check_target_module_exists(small_placement, "model.language_model.layers.5.mlp.down_proj")
    assert not check_target_module_exists(small_placement, "mtp.layers.0.mlp.down_proj")

    assert qwen35.model_name == "Qwen/Qwen3.5-9B"
    assert qwen35.quantization == "nf4"
    assert qwen35.output_dir != small.output_dir
    assert qwen35.target_modules == ("down_proj",)
    assert qwen35.lora_layers == tuple(range(8, 24))
    placement = LoraConfig(
        r=16,
        lora_alpha=16,
        target_modules=list(qwen35.target_modules),
        layers_to_transform=list(qwen35.lora_layers),
    )
    assert check_target_module_exists(placement, "model.layers.8.mlp.down_proj")
    assert check_target_module_exists(placement, "model.language_model.layers.23.mlp.down_proj")
    assert not check_target_module_exists(placement, "model.layers.7.mlp.down_proj")
    assert not check_target_module_exists(placement, "model.layers.8.mlp.up_proj")


def test_cli_quantization_overrides_the_file() -> None:
    config = parse_args(["--model", "qwen3.5-9b", "--data", "train.jsonl", "--quantization", "bf16", "--no-compile"])

    assert config.model_name == "Qwen/Qwen3.5-9B"
    assert config.quantization == "bf16"
    assert config.data_path == "train.jsonl"
    assert config.max_steps == 550
    assert config.warmup_steps == 5
    assert config.compile is False


def test_baseline_lr_schedule() -> None:
    assert baseline_lr_multiplier(0, 5, 550) == 0.2
    assert baseline_lr_multiplier(4, 5, 550) == 1.0
    assert baseline_lr_multiplier(5, 5, 550) == 1.0
    assert abs(baseline_lr_multiplier(549, 5, 550) - (1 / 545)) < 1e-12


def test_data_section_stays_out_of_finetune() -> None:
    from tdl_project.config import load_config

    cfg = load_config()
    assert cfg["openai"]["base_url"] == "http://127.0.0.1:8000/v1"
    assert cfg["gsm8k"]["train"] == "data/gsm8k/train.jsonl"
    composed = compose_config("qwen3.5-0.8b")
    assert "data" not in composed
    assert "openai" not in composed


def test_unknown_quantization_is_rejected() -> None:
    try:
        FinetuneConfig(quantization="fp4")
    except ValueError as exc:
        assert "bf16" in str(exc)
        assert "nf4" in str(exc)
        return
    raise AssertionError("expected ValueError")


if __name__ == "__main__":
    test_models_stack_on_common()
    test_cli_quantization_overrides_the_file()
    test_baseline_lr_schedule()
    test_data_section_stays_out_of_finetune()
    test_unknown_quantization_is_rejected()
    print("ok")
