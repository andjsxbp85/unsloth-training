import argparse
import json
import shutil
from pathlib import Path

import torch
from peft import PeftModel
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoProcessor,
    AutoTokenizer,
)


def get_dtype(dtype_name: str):
    if dtype_name == "bfloat16":
        return torch.bfloat16
    if dtype_name == "float16":
        return torch.float16
    if dtype_name == "float32":
        return torch.float32
    raise ValueError(f"Unsupported dtype: {dtype_name}")


def load_processor_or_tokenizer(adapter_dir: Path, base_dir: Path):
    """
    Untuk VLM, simpan processor.
    Untuk LLM text-only, tokenizer cukup.
    Prioritas:
    1. adapter_dir, karena hasil SFT kadang menyimpan chat_template/special tokens di sana
    2. base_dir, fallback jika adapter tidak menyimpan processor/tokenizer
    """
    for src in [adapter_dir, base_dir]:
        try:
            print(f"=== Loading processor from {src} ===")
            return AutoProcessor.from_pretrained(
                str(src),
                trust_remote_code=True,
            )
        except Exception as e:
            print(f"Processor not found/failed from {src}: {repr(e)}")

    for src in [adapter_dir, base_dir]:
        try:
            print(f"=== Loading tokenizer from {src} ===")
            return AutoTokenizer.from_pretrained(
                str(src),
                trust_remote_code=True,
            )
        except Exception as e:
            print(f"Tokenizer not found/failed from {src}: {repr(e)}")

    raise RuntimeError("Cannot load AutoProcessor or AutoTokenizer from adapter/base model.")


def is_multimodal_qwen(config) -> bool:
    model_type = getattr(config, "model_type", "") or ""
    architectures = getattr(config, "architectures", None) or []

    text = " ".join([model_type] + list(architectures)).lower()

    multimodal_keywords = [
        "vision",
        "vl",
        "qwen3_5forconditionalgeneration",
        "qwen2_5_vlforconditionalgeneration",
        "qwen2vlforconditionalgeneration",
    ]

    return any(k.lower() in text for k in multimodal_keywords)


def load_base_model(base_dir: Path, dtype, device_map: str, attn_implementation: str | None):
    config = AutoConfig.from_pretrained(
        str(base_dir),
        trust_remote_code=True,
    )

    model_type = getattr(config, "model_type", None)
    architectures = getattr(config, "architectures", None)

    print("=== Base config ===")
    print(f"model_type    : {model_type}")
    print(f"architectures : {architectures}")

    kwargs = dict(
        torch_dtype=dtype,
        device_map=device_map,
        trust_remote_code=True,
    )

    if attn_implementation:
        kwargs["attn_implementation"] = attn_implementation

    if is_multimodal_qwen(config):
        print("=== Detected multimodal / vision model ===")

        # Qwen3.5 vision / VL
        if architectures and "Qwen3_5ForConditionalGeneration" in architectures:
            from transformers import Qwen3_5ForConditionalGeneration

            return Qwen3_5ForConditionalGeneration.from_pretrained(
                str(base_dir),
                **kwargs,
            )

        # Qwen2.5-VL fallback, jika Anda juga pakai Qwen2.5-VL
        if architectures and "Qwen2_5_VLForConditionalGeneration" in architectures:
            from transformers import Qwen2_5_VLForConditionalGeneration

            return Qwen2_5_VLForConditionalGeneration.from_pretrained(
                str(base_dir),
                **kwargs,
            )

        # Generic fallback untuk model multimodal custom dengan trust_remote_code
        # Beberapa model remote-code bisa tetap resolve dari AutoModelForCausalLM,
        # tapi untuk Qwen3_5 vision official lebih aman pakai class eksplisit di atas.
        try:
            from transformers import AutoModelForImageTextToText

            return AutoModelForImageTextToText.from_pretrained(
                str(base_dir),
                **kwargs,
            )
        except Exception as e:
            print(f"AutoModelForImageTextToText failed: {repr(e)}")
            print("Fallback to AutoModelForCausalLM with trust_remote_code=True")

    print("=== Detected text-only causal LM or using fallback loader ===")
    return AutoModelForCausalLM.from_pretrained(
        str(base_dir),
        **kwargs,
    )


def copy_extra_files(src_dir: Path, dst_dir: Path):
    """
    Beberapa repo VLM punya file tambahan yang penting:
    - preprocessor_config.json
    - video/image processor config
    - chat template
    - custom remote-code files
    save_pretrained processor biasanya sudah menangani sebagian,
    tapi copy fallback ini membantu jika ada file yang tidak ikut tersimpan.
    """
    patterns = [
        "preprocessor_config.json",
        "processor_config.json",
        "chat_template.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "generation_config.json",
        "*.py",
    ]

    for pattern in patterns:
        for file in src_dir.glob(pattern):
            dst = dst_dir / file.name
            if file.is_file() and not dst.exists():
                print(f"Copying extra file: {file.name}")
                shutil.copy2(file, dst)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model", required=True)
    parser.add_argument("--lora_adapter", required=True)
    parser.add_argument("--output_dir", required=True)

    parser.add_argument(
        "--dtype",
        default="bfloat16",
        choices=["bfloat16", "float16", "float32"],
    )
    parser.add_argument(
        "--device_map",
        default="auto",
        help='Contoh: "auto", "cuda:0", atau "cpu"',
    )
    parser.add_argument(
        "--attn_implementation",
        default=None,
        help='Opsional: "sdpa", "flash_attention_2", atau biarkan kosong',
    )
    parser.add_argument(
        "--max_shard_size",
        default="5GB",
    )
    parser.add_argument(
        "--safe_merge",
        action="store_true",
        help="Aktifkan PEFT safe_merge untuk cek NaN pada adapter sebelum merge.",
    )

    args = parser.parse_args()

    base_dir = Path(args.base_model)
    adapter_dir = Path(args.lora_adapter)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dtype = get_dtype(args.dtype)

    print("=== Loading processor/tokenizer ===")
    processor_or_tokenizer = load_processor_or_tokenizer(adapter_dir, base_dir)

    print("=== Loading base model ===")
    model = load_base_model(
        base_dir=base_dir,
        dtype=dtype,
        device_map=args.device_map,
        attn_implementation=args.attn_implementation,
    )

    print("=== Loading LoRA adapter ===")
    model = PeftModel.from_pretrained(
        model,
        str(adapter_dir),
        torch_dtype=dtype,
    )

    print("=== Merging LoRA into base model ===")
    model = model.merge_and_unload(
        safe_merge=args.safe_merge,
    )

    # Hindari menyimpan cache training/inference yang tidak perlu
    if hasattr(model, "config"):
        model.config.use_cache = True

    print("=== Saving merged model ===")
    model.save_pretrained(
        str(output_dir),
        safe_serialization=True,
        max_shard_size=args.max_shard_size,
    )

    print("=== Saving processor/tokenizer ===")
    processor_or_tokenizer.save_pretrained(str(output_dir))

    print("=== Copying extra config/code files if needed ===")
    copy_extra_files(base_dir, output_dir)
    copy_extra_files(adapter_dir, output_dir)

    print(f"Done. Merged model saved to: {output_dir}")


if __name__ == "__main__":
    main()