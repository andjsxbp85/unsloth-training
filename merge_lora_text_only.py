import argparse
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model", required=True)
    parser.add_argument("--lora_adapter", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    parser.add_argument("--max_shard_size", default="5GB")
    parser.add_argument("--safe_merge", action="store_true")
    args = parser.parse_args()

    base_model = Path(args.base_model)
    lora_adapter = Path(args.lora_adapter)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.dtype == "bfloat16":
        dtype = torch.bfloat16
    elif args.dtype == "float16":
        dtype = torch.float16
    else:
        dtype = torch.float32

    print("=== Loading tokenizer ===", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(
        str(lora_adapter),
        trust_remote_code=True,
    )

    print("=== Loading base model as AutoModelForCausalLM ===", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(base_model),
        trust_remote_code=True,
        torch_dtype=dtype,
        device_map="auto",
    )

    print("=== Loading LoRA adapter ===", flush=True)
    model = PeftModel.from_pretrained(
        model,
        str(lora_adapter),
        torch_dtype=dtype,
    )

    print("=== Merging LoRA ===", flush=True)
    model = model.merge_and_unload(
        safe_merge=args.safe_merge,
    )

    if hasattr(model, "config"):
        model.config.use_cache = True

    print("=== Saving merged model ===", flush=True)
    model.save_pretrained(
        str(output_dir),
        safe_serialization=True,
        max_shard_size=args.max_shard_size,
    )

    tokenizer.save_pretrained(str(output_dir))

    print(f"Done: {output_dir}", flush=True)


if __name__ == "__main__":
    main()
