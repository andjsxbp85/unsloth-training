#!/usr/bin/env python3
import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

import evaluate


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []

    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()

            if not line:
                continue

            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSON at {path}:{line_no}: {e}") from e

    return rows


def write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False))
            f.write("\n")


def write_json(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def extract_prompt_and_reference(
    example: Dict[str, Any],
) -> Optional[Tuple[List[Dict[str, str]], str]]:
    """
    Dataset diasumsikan format:
    {
      "messages": [
        {"role": "system", "content": "..."},
        {"role": "user", "content": "..."},
        {"role": "assistant", "content": "..."}
      ]
    }

    Reference diambil dari assistant terakhir.
    Prompt adalah semua messages sebelum assistant terakhir.
    """
    messages = example.get("messages")

    if not isinstance(messages, list) or len(messages) == 0:
        return None

    last_assistant_idx = None

    for idx in range(len(messages) - 1, -1, -1):
        msg = messages[idx]

        if not isinstance(msg, dict):
            return None

        if msg.get("role") == "assistant":
            content = msg.get("content")

            if isinstance(content, str) and content.strip():
                last_assistant_idx = idx
                break

    if last_assistant_idx is None:
        return None

    reference = messages[last_assistant_idx]["content"].strip()
    prompt_messages = messages[:last_assistant_idx]

    cleaned_prompt = []

    for msg in prompt_messages:
        if not isinstance(msg, dict):
            return None

        role = msg.get("role")
        content = msg.get("content")

        if role not in {"system", "user", "assistant"}:
            return None

        if not isinstance(content, str) or not content.strip():
            return None

        cleaned_prompt.append(
            {
                "role": role,
                "content": content.strip(),
            }
        )

    if len(cleaned_prompt) == 0:
        return None

    return cleaned_prompt, reference


def build_prompt_text(tokenizer, messages: List[Dict[str, str]]) -> str:
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
    except Exception:
        # Fallback sederhana jika tokenizer tidak punya chat template.
        rendered = []

        for msg in messages:
            role = msg["role"]
            content = msg["content"]

            if role == "system":
                rendered.append(f"System: {content}")
            elif role == "user":
                rendered.append(f"User: {content}")
            elif role == "assistant":
                rendered.append(f"Assistant: {content}")

        rendered.append("Assistant:")
        return "\n".join(rendered)


def generate_batch(
    model,
    tokenizer,
    prompt_texts: List[str],
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    do_sample: bool,
) -> List[str]:
    inputs = tokenizer(
        prompt_texts,
        return_tensors="pt",
        padding=True,
        truncation=True,
    ).to(model.device)

    input_lengths = inputs["attention_mask"].sum(dim=1).tolist()

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=temperature if do_sample else None,
            top_p=top_p if do_sample else None,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    predictions = []

    for i, output_ids in enumerate(outputs):
        generated_ids = output_ids[int(input_lengths[i]) :]
        text = tokenizer.decode(
            generated_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True,
        )
        predictions.append(text.strip())

    return predictions


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model_path",
        type=str,
        required=True,
        help="Path merged model atau repo Hugging Face.",
    )
    parser.add_argument(
        "--test_file",
        type=str,
        default="data/merged/all-sr-sft-test-dataset.jsonl",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="outputs/eval_merged_model_rouge_bleu",
    )

    parser.add_argument("--max_seq_length", type=int, default=16384)
    parser.add_argument("--max_new_tokens", type=int, default=1024)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--max_samples", type=int, default=None)

    parser.add_argument("--dtype", type=str, default="bfloat16", choices=["bfloat16", "float16"])
    parser.add_argument("--device_map", type=str, default="auto")
    parser.add_argument("--trust_remote_code", action="store_true")

    parser.add_argument("--do_sample", action="store_true")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=1.0)

    args = parser.parse_args()

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    model_path = Path(args.model_path)
    test_file = Path(args.test_file)
    output_dir = Path(args.output_dir)

    predictions_path = output_dir / "predictions.jsonl"
    metrics_path = output_dir / "metrics.json"

    if not test_file.exists():
        raise FileNotFoundError(f"Test file tidak ditemukan: {test_file}")

    torch_dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float16

    print("=== Config ===", flush=True)
    print(f"Model path     : {args.model_path}", flush=True)
    print(f"Test file      : {test_file}", flush=True)
    print(f"Output dir     : {output_dir}", flush=True)
    print(f"Max seq length : {args.max_seq_length}", flush=True)
    print(f"Max new tokens : {args.max_new_tokens}", flush=True)
    print(f"Batch size     : {args.batch_size}", flush=True)
    print(f"Max samples    : {args.max_samples}", flush=True)
    print(f"Dtype          : {args.dtype}", flush=True)
    print(f"Device map     : {args.device_map}", flush=True)
    print()

    print("=== Loading tokenizer ===", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path,
        trust_remote_code=args.trust_remote_code,
        model_max_length=args.max_seq_length,
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    tokenizer.padding_side = "left"

    print("=== Loading merged model ===", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch_dtype,
        device_map=args.device_map,
        trust_remote_code=args.trust_remote_code,
    )
    model.eval()

    print("=== Loading test dataset ===", flush=True)
    rows = read_jsonl(test_file)

    if args.max_samples is not None:
        rows = rows[: args.max_samples]

    print(f"Total raw rows: {len(rows)}", flush=True)

    prepared = []
    skipped = 0

    for idx, row in enumerate(rows):
        extracted = extract_prompt_and_reference(row)

        if extracted is None:
            skipped += 1
            continue

        prompt_messages, reference = extracted
        prompt_text = build_prompt_text(tokenizer, prompt_messages)

        prepared.append(
            {
                "index": idx,
                "prompt_messages": prompt_messages,
                "prompt_text": prompt_text,
                "reference": reference,
            }
        )

    print(f"Prepared rows : {len(prepared)}", flush=True)
    print(f"Skipped rows  : {skipped}", flush=True)

    if len(prepared) == 0:
        raise RuntimeError("Tidak ada row valid untuk dievaluasi.")

    print("=== Generating predictions ===", flush=True)

    all_results = []
    all_predictions = []
    all_references = []

    for start in tqdm(range(0, len(prepared), args.batch_size)):
        batch = prepared[start : start + args.batch_size]
        prompt_texts = [item["prompt_text"] for item in batch]

        preds = generate_batch(
            model=model,
            tokenizer=tokenizer,
            prompt_texts=prompt_texts,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            do_sample=args.do_sample,
        )

        for item, pred in zip(batch, preds):
            result = {
                "index": item["index"],
                "prompt_messages": item["prompt_messages"],
                "reference": item["reference"],
                "prediction": pred,
            }

            all_results.append(result)
            all_predictions.append(pred)
            all_references.append(item["reference"])

    print("=== Saving predictions ===", flush=True)
    write_jsonl(predictions_path, all_results)
    print(f"Predictions saved to: {predictions_path}", flush=True)

    print("=== Computing ROUGE and BLEU ===", flush=True)

    rouge = evaluate.load("rouge")
    bleu = evaluate.load("bleu")

    rouge_scores = rouge.compute(
        predictions=all_predictions,
        references=all_references,
        use_stemmer=False,
    )

    bleu_scores = bleu.compute(
        predictions=all_predictions,
        references=[[ref] for ref in all_references],
    )

    metrics = {
        "num_raw_rows": len(rows),
        "num_prepared_rows": len(prepared),
        "num_skipped_rows": skipped,
        "model_path": args.model_path,
        "test_file": str(test_file),
        "generation": {
            "max_new_tokens": args.max_new_tokens,
            "do_sample": args.do_sample,
            "temperature": args.temperature,
            "top_p": args.top_p,
        },
        "rouge": rouge_scores,
        "bleu": bleu_scores,
    }

    print("=== Metrics ===", flush=True)
    print(json.dumps(metrics, ensure_ascii=False, indent=2), flush=True)

    write_json(metrics_path, metrics)
    print(f"Metrics saved to: {metrics_path}", flush=True)

    print("Evaluation complete.", flush=True)


if __name__ == "__main__":
    main()