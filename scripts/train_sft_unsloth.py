import os
import json
import argparse
from pathlib import Path
from typing import Dict, Any, List

import torch
from datasets import load_dataset

from unsloth import FastLanguageModel
from trl import SFTTrainer, SFTConfig

try:
    from unsloth.chat_templates import train_on_responses_only
except Exception:
    train_on_responses_only = None


def parse_args():
    parser = argparse.ArgumentParser(
        description="SFT training with Unsloth for Qwen3.5 CPT model"
    )

    # Paths
    parser.add_argument(
        "--model-path",
        type=str,
        default="/home/jovyan/work/anjas/models/ub-sr-02-qwen3.5-9b-cpt-final",
    )
    parser.add_argument(
        "--train-file",
        type=str,
        default="/home/jovyan/work/anjas/Training All/sft_qwen35_sr/data/merged/all-sr-sft-train-dataset.jsonl",
    )
    parser.add_argument(
        "--valid-file",
        type=str,
        default="/home/jovyan/work/anjas/Training All/sft_qwen35_sr/data/merged/all-sr-sft-validate-dataset.jsonl",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="/home/jovyan/work/anjas/Training All/sft_qwen35_sr/outputs/all-sr-qwen35-9b-sft-lora",
    )

    # Model / sequence
    parser.add_argument("--max-seq-length", type=int, default=8192)
    parser.add_argument("--load-in-4bit", action="store_true", default=True)
    parser.add_argument("--no-load-in-4bit", action="store_false", dest="load_in_4bit")
    parser.add_argument("--dtype", type=str, default="bf16", choices=["bf16", "fp16", "auto"])

    # LoRA
    parser.add_argument("--lora-r", type=int, default=64)
    parser.add_argument("--lora-alpha", type=int, default=128)
    parser.add_argument("--lora-dropout", type=float, default=0.0)
    parser.add_argument("--bias", type=str, default="none")
    parser.add_argument(
        "--target-modules",
        type=str,
        default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
        help="Comma-separated LoRA target modules",
    )

    # Training
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--per-device-train-batch-size", type=int, default=1)
    parser.add_argument("--per-device-eval-batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--lr-scheduler-type", type=str, default="cosine")
    parser.add_argument("--optim", type=str, default="adamw_8bit")
    parser.add_argument("--seed", type=int, default=3407)

    # Logging / eval / save
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--eval-steps", type=int, default=100)
    parser.add_argument("--save-steps", type=int, default=100)
    parser.add_argument("--save-total-limit", type=int, default=3)
    parser.add_argument("--report-to", type=str, default="wandb", choices=["wandb", "none"])
    parser.add_argument("--wandb-project", type=str, default="all-sr-sft")
    parser.add_argument("--wandb-run-name", type=str, default=None)

    # Dataset processing
    parser.add_argument("--dataset-num-proc", type=int, default=4)
    parser.add_argument("--packing", action="store_true", default=False)

    # Response-only training
    parser.add_argument("--train-on-responses-only", action="store_true", default=True)
    parser.add_argument(
        "--no-train-on-responses-only",
        action="store_false",
        dest="train_on_responses_only",
    )

    # Save options
    parser.add_argument("--save-lora", action="store_true", default=True)
    parser.add_argument("--save-merged-16bit", action="store_true", default=False)

    return parser.parse_args()


def validate_paths(args):
    for name, path in [
        ("model-path", args.model_path),
        ("train-file", args.train_file),
        ("valid-file", args.valid_file),
    ]:
        if not Path(path).exists():
            raise FileNotFoundError(f"{name} tidak ditemukan: {path}")

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)


def get_torch_dtype(dtype_arg: str):
    if dtype_arg == "bf16":
        return torch.bfloat16
    if dtype_arg == "fp16":
        return torch.float16
    return None


def normalize_messages(example: Dict[str, Any]) -> List[Dict[str, str]]:
    messages = example.get("messages")

    if not isinstance(messages, list):
        raise ValueError("Row dataset tidak memiliki field 'messages' berupa list.")

    cleaned = []
    for msg in messages:
        if not isinstance(msg, dict):
            continue

        role = msg.get("role")
        content = msg.get("content")

        if role not in {"system", "user", "assistant"}:
            continue

        if content is None:
            content = ""

        if not isinstance(content, str):
            content = json.dumps(content, ensure_ascii=False)

        content = content.strip()
        if not content:
            continue

        cleaned.append({"role": role, "content": content})

    has_user = any(m["role"] == "user" for m in cleaned)
    has_assistant = any(m["role"] == "assistant" for m in cleaned)

    if not has_user or not has_assistant:
        raise ValueError("Row dataset harus memiliki minimal 1 user dan 1 assistant message.")

    return cleaned


def build_formatting_fn(tokenizer):
    def formatting_fn(example):
        messages = normalize_messages(example)

        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
        )

        if tokenizer.eos_token and not text.endswith(tokenizer.eos_token):
            text += tokenizer.eos_token

        return {"text": text}

    return formatting_fn


def main():
    args = parse_args()
    validate_paths(args)

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    if args.report_to == "wandb":
        os.environ.setdefault("WANDB_PROJECT", args.wandb_project)
        if args.wandb_run_name:
            os.environ.setdefault("WANDB_NAME", args.wandb_run_name)

    print("=== Config ===")
    for key, value in vars(args).items():
        print(f"{key}: {value}", flush=True)

    print("\n=== Loading model ===", flush=True)

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.model_path,
        max_seq_length=args.max_seq_length,
        dtype=get_torch_dtype(args.dtype),
        load_in_4bit=args.load_in_4bit,
        trust_remote_code=True,
    )

    # Pastikan pad token aman untuk batching
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    target_modules = [
        item.strip()
        for item in args.target_modules.split(",")
        if item.strip()
    ]

    print("\n=== Adding LoRA adapters ===", flush=True)

    model = FastLanguageModel.get_peft_model(
        model,
        r=args.lora_r,
        target_modules=target_modules,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias=args.bias,
        use_gradient_checkpointing="unsloth",
        random_state=args.seed,
        use_rslora=False,
        loftq_config=None,
    )

    print("\n=== Loading dataset ===", flush=True)

    raw_dataset = load_dataset(
        "json",
        data_files={
            "train": args.train_file,
            "validation": args.valid_file,
        },
    )

    print(raw_dataset, flush=True)

    print("\n=== Formatting chat dataset ===", flush=True)

    formatting_fn = build_formatting_fn(tokenizer)

    dataset = raw_dataset.map(
        formatting_fn,
        remove_columns=raw_dataset["train"].column_names,
        num_proc=args.dataset_num_proc,
        desc="Applying chat template",
    )

    print(dataset, flush=True)

    print("\n=== Sample formatted text ===", flush=True)
    print(dataset["train"][0]["text"][:2000], flush=True)

    report_to = [] if args.report_to == "none" else [args.report_to]

    training_args = SFTConfig(
        output_dir=args.output_dir,
        dataset_text_field="text",
        max_seq_length=args.max_seq_length,
        packing=args.packing,

        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,

        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        lr_scheduler_type=args.lr_scheduler_type,
        optim=args.optim,

        logging_steps=args.logging_steps,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,

        bf16=(args.dtype == "bf16"),
        fp16=(args.dtype == "fp16"),
        seed=args.seed,

        report_to=report_to,
        run_name=args.wandb_run_name,

        remove_unused_columns=True,
        dataloader_num_workers=2,
        gradient_checkpointing=True,
    )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        args=training_args,
    )

    if args.train_on_responses_only:
        if train_on_responses_only is None:
            print(
                "WARNING: train_on_responses_only tidak tersedia pada versi Unsloth ini. "
                "Training akan berjalan pada seluruh token sequence.",
                flush=True,
            )
        else:
            print("\n=== Enabling response-only loss masking ===", flush=True)
            trainer = train_on_responses_only(
                trainer,
                instruction_part="<|im_start|>user\n",
                response_part="<|im_start|>assistant\n",
            )

    print("\n=== Starting training ===", flush=True)
    trainer.train()

    print("\n=== Saving model ===", flush=True)

    if args.save_lora:
        lora_dir = str(Path(args.output_dir) / "lora_adapter")
        model.save_pretrained(lora_dir)
        tokenizer.save_pretrained(lora_dir)
        print(f"LoRA adapter saved to: {lora_dir}", flush=True)

    if args.save_merged_16bit:
        merged_dir = str(Path(args.output_dir) / "merged_16bit")
        model.save_pretrained_merged(
            merged_dir,
            tokenizer,
            save_method="merged_16bit",
        )
        print(f"Merged 16-bit model saved to: {merged_dir}", flush=True)

    print("\n=== Done ===", flush=True)


if __name__ == "__main__":
    main()
