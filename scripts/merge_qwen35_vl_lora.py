"""
python merge_qwen35_vl_lora.py \
  --train_output_dir "/home/jovyan/work/anjas/Training All/sft_qwen35_sr/outputs/all-sr-qwen35-9b-cpt-sft-fa2-r32-seq4096-e1-fast" \
  --output_dir "/home/jovyan/work/anjas/models/all-sr-qwen35-9b-cpt-sft-merged-3396/merged-vl" \
  --dtype bfloat16 \
  --device_map auto \
  --max_shard_size 5GB \
  --keep_use_cache
"""
import argparse
import importlib
import json
import re
import shutil
from pathlib import Path
from typing import Optional, Tuple

import torch
from peft import PeftModel
from transformers import (
    AutoConfig,
    AutoTokenizer,
    AutoProcessor,
    AutoModelForCausalLM,
)

try:
    from transformers import AutoModelForImageTextToText
except Exception:
    AutoModelForImageTextToText = None

try:
    from transformers import AutoModelForVision2Seq
except Exception:
    AutoModelForVision2Seq = None


ADAPTER_MODEL_FILES = [
    "adapter_model.safetensors",
    "adapter_model.bin",
]

PROCESSOR_FILES = [
    "processor_config.json",
    "preprocessor_config.json",
    "image_processor_config.json",
    "video_processor_config.json",
    "chat_template.json",
    "tokenizer_config.json",
    "tokenizer.json",
    "special_tokens_map.json",
    "vocab.json",
    "merges.txt",
]


def parse_dtype(dtype_name: str):
    if dtype_name == "bfloat16":
        return torch.bfloat16
    if dtype_name == "float16":
        return torch.float16
    if dtype_name == "float32":
        return torch.float32
    if dtype_name == "auto":
        return "auto"
    raise ValueError(f"Unsupported dtype: {dtype_name}")


def is_adapter_dir(path: Path) -> bool:
    if not path.is_dir():
        return False

    has_config = (path / "adapter_config.json").exists()
    has_weights = any((path / f).exists() for f in ADAPTER_MODEL_FILES)

    return has_config and has_weights


def find_latest_checkpoint(train_output_dir: Path) -> Path:
    """
    Find latest checkpoint-N directory that contains LoRA adapter files.
    Example:
      checkpoint-1400
      checkpoint-2100
      checkpoint-2800
      checkpoint-3396  <- selected
    """
    if not train_output_dir.exists():
        raise FileNotFoundError(f"train_output_dir not found: {train_output_dir}")

    candidates = []

    for child in train_output_dir.iterdir():
        if not child.is_dir():
            continue

        m = re.fullmatch(r"checkpoint-(\d+)", child.name)
        if not m:
            continue

        step = int(m.group(1))

        if is_adapter_dir(child):
            candidates.append((step, child))
            continue

        # Some trainers may save adapter inside checkpoint-N/lora_adapter
        nested = child / "lora_adapter"
        if is_adapter_dir(nested):
            candidates.append((step, nested))

    if not candidates:
        raise FileNotFoundError(
            f"No valid checkpoint-* adapter directory found in: {train_output_dir}"
        )

    candidates.sort(key=lambda x: x[0])
    return candidates[-1][1]


def read_adapter_config(adapter_dir: Path) -> dict:
    cfg_path = adapter_dir / "adapter_config.json"
    if not cfg_path.exists():
        raise FileNotFoundError(f"adapter_config.json not found in: {adapter_dir}")

    with cfg_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def infer_base_model(adapter_config: dict, explicit_base_model: Optional[str]) -> str:
    if explicit_base_model:
        return explicit_base_model

    base_model = adapter_config.get("base_model_name_or_path")
    if not base_model:
        raise ValueError(
            "Base model path is not provided and not found in adapter_config.json. "
            "Please pass --base_model."
        )

    return base_model


def get_architecture_from_config(base_model: str) -> Tuple[Optional[str], Optional[str]]:
    """
    Returns:
      architecture name, model_type
    """
    cfg = AutoConfig.from_pretrained(
        base_model,
        trust_remote_code=True,
    )

    architectures = getattr(cfg, "architectures", None) or []
    model_type = getattr(cfg, "model_type", None)

    arch = architectures[0] if architectures else None
    return arch, model_type


def load_with_dynamic_architecture(
    base_model: str,
    adapter_config: dict,
    dtype,
    device_map: str,
    attn_implementation: Optional[str],
    offload_folder: Optional[str],
):
    """
    Priority:
    1. Load exact class from adapter_config auto_mapping:
       transformers.models.qwen3_5.modeling_qwen3_5.Qwen3_5ForConditionalGeneration
    2. AutoModelForImageTextToText
    3. AutoModelForVision2Seq
    4. AutoModelForCausalLM fallback
    """

    auto_mapping = adapter_config.get("auto_mapping") or {}
    parent_library = auto_mapping.get("parent_library")
    base_model_class = auto_mapping.get("base_model_class")

    common_kwargs = dict(
        trust_remote_code=True,
        torch_dtype=dtype,
        device_map=device_map,
        low_cpu_mem_usage=True,
    )

    if attn_implementation:
        common_kwargs["attn_implementation"] = attn_implementation

    if offload_folder:
        common_kwargs["offload_folder"] = offload_folder

    # 1. Exact architecture class from adapter_config.json
    if parent_library and base_model_class:
        try:
            print(
                f"=== Loading base model with exact architecture: "
                f"{parent_library}.{base_model_class} ===",
                flush=True,
            )
            module = importlib.import_module(parent_library)
            model_cls = getattr(module, base_model_class)
            return model_cls.from_pretrained(base_model, **common_kwargs)
        except Exception as e:
            print(
                f"WARNING: Failed to load exact architecture "
                f"{parent_library}.{base_model_class}: {repr(e)}",
                flush=True,
            )

    # 2. Multimodal image-text auto class
    if AutoModelForImageTextToText is not None:
        try:
            print("=== Loading base model with AutoModelForImageTextToText ===", flush=True)
            return AutoModelForImageTextToText.from_pretrained(base_model, **common_kwargs)
        except Exception as e:
            print(
                f"WARNING: AutoModelForImageTextToText failed: {repr(e)}",
                flush=True,
            )

    # 3. Vision2Seq auto class
    if AutoModelForVision2Seq is not None:
        try:
            print("=== Loading base model with AutoModelForVision2Seq ===", flush=True)
            return AutoModelForVision2Seq.from_pretrained(base_model, **common_kwargs)
        except Exception as e:
            print(
                f"WARNING: AutoModelForVision2Seq failed: {repr(e)}",
                flush=True,
            )

    # 4. Last fallback for text-only compatible configs
    print("=== Loading base model with AutoModelForCausalLM fallback ===", flush=True)
    return AutoModelForCausalLM.from_pretrained(base_model, **common_kwargs)


def save_tokenizer_and_processor(
    source_dirs,
    output_dir: Path,
):
    """
    Save tokenizer and processor for multimodal inference.
    Tries AutoProcessor first, then copies important processor files if needed.
    """

    saved_tokenizer = False
    saved_processor = False

    for source_dir in source_dirs:
        source_dir = Path(source_dir)
        if not source_dir.exists():
            continue

        if not saved_tokenizer:
            try:
                print(f"=== Saving tokenizer from: {source_dir} ===", flush=True)
                tokenizer = AutoTokenizer.from_pretrained(
                    str(source_dir),
                    trust_remote_code=True,
                )
                tokenizer.save_pretrained(str(output_dir))
                saved_tokenizer = True
            except Exception as e:
                print(
                    f"WARNING: Failed saving tokenizer from {source_dir}: {repr(e)}",
                    flush=True,
                )

        if not saved_processor:
            try:
                print(f"=== Saving processor from: {source_dir} ===", flush=True)
                processor = AutoProcessor.from_pretrained(
                    str(source_dir),
                    trust_remote_code=True,
                )
                processor.save_pretrained(str(output_dir))
                saved_processor = True
            except Exception as e:
                print(
                    f"WARNING: Failed saving processor from {source_dir}: {repr(e)}",
                    flush=True,
                )

    # Fallback: copy processor/tokenizer config files manually
    print("=== Copying processor/tokenizer sidecar files if present ===", flush=True)

    for source_dir in source_dirs:
        source_dir = Path(source_dir)
        if not source_dir.exists():
            continue

        for filename in PROCESSOR_FILES:
            src = source_dir / filename
            dst = output_dir / filename
            if src.exists() and not dst.exists():
                print(f"Copying {src} -> {dst}", flush=True)
                shutil.copy2(src, dst)


def main():
    parser = argparse.ArgumentParser(
        description="Merge Qwen3.5/Qwen3-VL LoRA adapter into base model."
    )

    parser.add_argument(
        "--train_output_dir",
        type=str,
        default=None,
        help=(
            "Training output directory containing checkpoint-N folders. "
            "If provided and --lora_adapter is not provided, the latest checkpoint-N is used."
        ),
    )
    parser.add_argument(
        "--lora_adapter",
        type=str,
        default=None,
        help="Explicit LoRA adapter directory. Overrides --train_output_dir latest checkpoint selection.",
    )
    parser.add_argument(
        "--base_model",
        type=str,
        default=None,
        help=(
            "Base model path. Optional if adapter_config.json contains "
            "base_model_name_or_path."
        ),
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Output directory for merged full model.",
    )
    parser.add_argument(
        "--dtype",
        default="bfloat16",
        choices=["auto", "bfloat16", "float16", "float32"],
    )
    parser.add_argument(
        "--device_map",
        default="auto",
        help='Usually "auto". Use "cuda" only if the model fits on one GPU.',
    )
    parser.add_argument(
        "--attn_implementation",
        default=None,
        choices=[None, "eager", "sdpa", "flash_attention_2"],
        help="Optional attention implementation.",
    )
    parser.add_argument(
        "--max_shard_size",
        default="5GB",
    )
    parser.add_argument(
        "--safe_merge",
        action="store_true",
        help="Enable PEFT safe_merge NaN checks.",
    )
    parser.add_argument(
        "--offload_folder",
        default=None,
        help="Optional offload folder for device_map=auto if CPU/disk offload is needed.",
    )
    parser.add_argument(
        "--keep_use_cache",
        action="store_true",
        help="Set config.use_cache=True for inference after merge.",
    )

    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.lora_adapter:
        adapter_dir = Path(args.lora_adapter)
        print(f"=== Using explicit LoRA adapter: {adapter_dir} ===", flush=True)
    else:
        if not args.train_output_dir:
            raise ValueError("Please provide either --lora_adapter or --train_output_dir.")
        train_output_dir = Path(args.train_output_dir)
        adapter_dir = find_latest_checkpoint(train_output_dir)
        print(f"=== Using latest checkpoint adapter: {adapter_dir} ===", flush=True)

    if not is_adapter_dir(adapter_dir):
        raise FileNotFoundError(
            f"Invalid LoRA adapter directory: {adapter_dir}\n"
            f"Expected adapter_config.json and adapter_model.safetensors/bin."
        )

    print("=== Reading adapter_config.json ===", flush=True)
    adapter_config = read_adapter_config(adapter_dir)

    base_model = infer_base_model(adapter_config, args.base_model)
    print(f"=== Base model: {base_model} ===", flush=True)

    arch, model_type = get_architecture_from_config(base_model)
    print(f"=== Base architecture: {arch} ===", flush=True)
    print(f"=== Base model_type: {model_type} ===", flush=True)

    dtype = parse_dtype(args.dtype)

    print("=== Loading base multimodal model ===", flush=True)
    model = load_with_dynamic_architecture(
        base_model=base_model,
        adapter_config=adapter_config,
        dtype=dtype,
        device_map=args.device_map,
        attn_implementation=args.attn_implementation,
        offload_folder=args.offload_folder,
    )

    print("=== Loading LoRA adapter ===", flush=True)
    model = PeftModel.from_pretrained(
        model,
        str(adapter_dir),
        torch_dtype=dtype if dtype != "auto" else None,
        is_trainable=False,
    )

    print("=== Merging LoRA into base model ===", flush=True)
    model = model.merge_and_unload(
        safe_merge=args.safe_merge,
    )

    if args.keep_use_cache and hasattr(model, "config"):
        print("=== Setting config.use_cache=True for inference ===", flush=True)
        model.config.use_cache = True

    if hasattr(model, "generation_config"):
        try:
            model.generation_config.use_cache = True
        except Exception:
            pass

    print("=== Saving merged model ===", flush=True)
    model.save_pretrained(
        str(output_dir),
        safe_serialization=True,
        max_shard_size=args.max_shard_size,
    )

    if hasattr(model, "config"):
        model.config.save_pretrained(str(output_dir))

    if hasattr(model, "generation_config"):
        model.generation_config.save_pretrained(str(output_dir))

    print("=== Saving tokenizer and processor ===", flush=True)

    source_dirs = [
        adapter_dir,
        base_model,
    ]

    # Also include train output root if available, because processor_config.json
    # sometimes exists at root/lora_adapter or root, not inside checkpoint-N.
    if args.train_output_dir:
        source_dirs.insert(0, Path(args.train_output_dir))
        source_dirs.insert(0, Path(args.train_output_dir) / "lora_adapter")

    save_tokenizer_and_processor(
        source_dirs=source_dirs,
        output_dir=output_dir,
    )

    print("=== Done ===", flush=True)
    print(f"Merged model saved to: {output_dir}", flush=True)


if __name__ == "__main__":
    main()