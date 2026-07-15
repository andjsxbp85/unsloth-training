#!/usr/bin/env python3
import argparse
import csv
import json
from pathlib import Path
from statistics import mean

from transformers import AutoTokenizer


USER_MARKER = "<|im_start|>user\n"
ASSISTANT_MARKER = "<|im_start|>assistant\n"
IM_END = "<|im_end|>"


def percentile(values, q):
    if not values:
        return None

    values = sorted(values)

    if len(values) == 1:
        return values[0]

    idx = int(round((len(values) - 1) * q))
    idx = max(0, min(idx, len(values) - 1))

    return values[idx]


def safe_get_metadata(row):
    metadata = row.get("metadata")
    if isinstance(metadata, dict):
        return metadata
    return {}


def count_tokens(tokenizer, text):
    return len(
        tokenizer(
            text,
            add_special_tokens=False,
            truncation=False,
        )["input_ids"]
    )


def render_chatml(tokenizer, messages):
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,
    )


def analyze_file(tokenizer, file_path: Path, max_seq_length: int, out_dir: Path):
    print()
    print("=" * 80)
    print(f"Analyzing: {file_path}")
    print("=" * 80)

    out_dir.mkdir(parents=True, exist_ok=True)

    csv_path = out_dir / f"{file_path.stem}_token_rows.csv"
    problem_jsonl_path = out_dir / f"{file_path.stem}_problem_rows.jsonl"
    summary_json_path = out_dir / f"{file_path.stem}_summary.json"

    rows_for_csv = []
    problem_rows = []

    total_rows = 0
    bad_json_rows = 0
    invalid_message_rows = 0

    total_lengths = []
    prompt_lengths = []
    assistant_lengths = []

    over_limit_count = 0
    no_assistant_marker_before = 0
    no_assistant_marker_after = 0
    empty_assistant_after = 0
    assistant_lost_after_trunc = 0
    response_target_missing_after_trunc = 0

    max_row = None

    with file_path.open("r", encoding="utf-8") as f:
        for row_id, line in enumerate(f):
            line = line.strip()

            if not line:
                continue

            total_rows += 1

            try:
                row = json.loads(line)
            except Exception as e:
                bad_json_rows += 1
                problem_rows.append({
                    "row_id": row_id,
                    "problem": "BAD_JSON",
                    "error": repr(e),
                    "line_head": line[:1000],
                })
                continue

            messages = row.get("messages")

            if not isinstance(messages, list):
                invalid_message_rows += 1
                problem_rows.append({
                    "row_id": row_id,
                    "problem": "MESSAGES_NOT_LIST",
                    "keys": list(row.keys()),
                })
                continue

            try:
                text = render_chatml(tokenizer, messages)
            except Exception as e:
                invalid_message_rows += 1
                problem_rows.append({
                    "row_id": row_id,
                    "problem": "APPLY_CHAT_TEMPLATE_FAILED",
                    "error": repr(e),
                    "messages_head": str(messages)[:1000],
                })
                continue

            total_token_len = count_tokens(tokenizer, text)

            has_assistant_before = ASSISTANT_MARKER in text

            if not has_assistant_before:
                no_assistant_marker_before += 1

            if has_assistant_before:
                before_assistant = text.split(ASSISTANT_MARKER, 1)[0] + ASSISTANT_MARKER
                assistant_part = text.split(ASSISTANT_MARKER, 1)[-1]
                assistant_clean = assistant_part.replace(IM_END, "").strip()

                prompt_token_len = count_tokens(tokenizer, before_assistant)
                assistant_token_len = count_tokens(tokenizer, assistant_clean)
            else:
                prompt_token_len = None
                assistant_token_len = None

            tokenized_trunc = tokenizer(
                text,
                add_special_tokens=False,
                truncation=True,
                max_length=max_seq_length,
            )

            trunc_text = tokenizer.decode(
                tokenized_trunc["input_ids"],
                skip_special_tokens=False,
            )

            has_assistant_after = ASSISTANT_MARKER in trunc_text

            if not has_assistant_after:
                no_assistant_marker_after += 1

            response_non_empty_after = False

            if has_assistant_after:
                assistant_after = trunc_text.rsplit(ASSISTANT_MARKER, 1)[-1]
                assistant_after_clean = assistant_after.replace(IM_END, "").strip()
                response_non_empty_after = bool(assistant_after_clean)

                if not response_non_empty_after:
                    empty_assistant_after += 1
            else:
                assistant_after_clean = ""

            if has_assistant_before and not has_assistant_after:
                assistant_lost_after_trunc += 1

            target_missing_after_trunc = not (has_assistant_after and response_non_empty_after)

            if target_missing_after_trunc:
                response_target_missing_after_trunc += 1

            over_limit = total_token_len > max_seq_length

            if over_limit:
                over_limit_count += 1

            metadata = safe_get_metadata(row)

            item = {
                "row_id": row_id,
                "token_length": total_token_len,
                "prompt_token_length": prompt_token_len,
                "assistant_token_length": assistant_token_len,
                "over_max_seq_length": over_limit,
                "has_assistant_marker_before": has_assistant_before,
                "has_assistant_marker_after_trunc": has_assistant_after,
                "response_non_empty_after_trunc": response_non_empty_after,
                "target_missing_after_trunc": target_missing_after_trunc,
                "metadata_source": metadata.get("source") or metadata.get("dataset") or metadata.get("team") or "",
                "metadata": json.dumps(metadata, ensure_ascii=False),
            }

            rows_for_csv.append(item)

            total_lengths.append(total_token_len)

            if prompt_token_len is not None:
                prompt_lengths.append(prompt_token_len)

            if assistant_token_len is not None:
                assistant_lengths.append(assistant_token_len)

            if max_row is None or total_token_len > max_row["token_length"]:
                max_row = {
                    "row_id": row_id,
                    "token_length": total_token_len,
                    "text_tail": text[-1500:],
                    "metadata": metadata,
                }

            if (
                over_limit
                or not has_assistant_before
                or not has_assistant_after
                or not response_non_empty_after
            ):
                problem_rows.append({
                    "row_id": row_id,
                    "token_length": total_token_len,
                    "prompt_token_length": prompt_token_len,
                    "assistant_token_length": assistant_token_len,
                    "over_max_seq_length": over_limit,
                    "has_assistant_marker_before": has_assistant_before,
                    "has_assistant_marker_after_trunc": has_assistant_after,
                    "response_non_empty_after_trunc": response_non_empty_after,
                    "target_missing_after_trunc": target_missing_after_trunc,
                    "metadata": metadata,
                    "text_tail": text[-1500:],
                    "trunc_text_tail": trunc_text[-1500:],
                    "assistant_after_head": assistant_after_clean[:1000],
                })

            if total_rows % 5000 == 0:
                print(f"Processed {total_rows:,} rows...", flush=True)

    with csv_path.open("w", encoding="utf-8", newline="") as f:
        fieldnames = [
            "row_id",
            "token_length",
            "prompt_token_length",
            "assistant_token_length",
            "over_max_seq_length",
            "has_assistant_marker_before",
            "has_assistant_marker_after_trunc",
            "response_non_empty_after_trunc",
            "target_missing_after_trunc",
            "metadata_source",
            "metadata",
        ]

        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows_for_csv)

    with problem_jsonl_path.open("w", encoding="utf-8") as f:
        for row in problem_rows:
            f.write(json.dumps(row, ensure_ascii=False))
            f.write("\n")

    summary = {
        "file": str(file_path),
        "max_seq_length": max_seq_length,
        "total_rows": total_rows,
        "bad_json_rows": bad_json_rows,
        "invalid_message_rows": invalid_message_rows,
        "over_max_seq_length_count": over_limit_count,
        "no_assistant_marker_before_count": no_assistant_marker_before,
        "no_assistant_marker_after_trunc_count": no_assistant_marker_after,
        "empty_assistant_after_trunc_count": empty_assistant_after,
        "assistant_lost_after_trunc_count": assistant_lost_after_trunc,
        "response_target_missing_after_trunc_count": response_target_missing_after_trunc,
        "response_target_missing_after_trunc_ratio": (
            response_target_missing_after_trunc / total_rows if total_rows else None
        ),
        "total_token_stats": {
            "min": min(total_lengths) if total_lengths else None,
            "avg": mean(total_lengths) if total_lengths else None,
            "p50": percentile(total_lengths, 0.50),
            "p75": percentile(total_lengths, 0.75),
            "p90": percentile(total_lengths, 0.90),
            "p95": percentile(total_lengths, 0.95),
            "p99": percentile(total_lengths, 0.99),
            "max": max(total_lengths) if total_lengths else None,
        },
        "prompt_token_stats": {
            "min": min(prompt_lengths) if prompt_lengths else None,
            "avg": mean(prompt_lengths) if prompt_lengths else None,
            "p50": percentile(prompt_lengths, 0.50),
            "p75": percentile(prompt_lengths, 0.75),
            "p90": percentile(prompt_lengths, 0.90),
            "p95": percentile(prompt_lengths, 0.95),
            "p99": percentile(prompt_lengths, 0.99),
            "max": max(prompt_lengths) if prompt_lengths else None,
        },
        "assistant_token_stats": {
            "min": min(assistant_lengths) if assistant_lengths else None,
            "avg": mean(assistant_lengths) if assistant_lengths else None,
            "p50": percentile(assistant_lengths, 0.50),
            "p75": percentile(assistant_lengths, 0.75),
            "p90": percentile(assistant_lengths, 0.90),
            "p95": percentile(assistant_lengths, 0.95),
            "p99": percentile(assistant_lengths, 0.99),
            "max": max(assistant_lengths) if assistant_lengths else None,
        },
        "max_row": max_row,
        "csv_path": str(csv_path),
        "problem_jsonl_path": str(problem_jsonl_path),
    }

    with summary_json_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print()
    print("Summary:")
    print(json.dumps(summary, ensure_ascii=False, indent=2)[:5000])
    print()
    print("Saved:")
    print("CSV rows    :", csv_path)
    print("Problem rows:", problem_jsonl_path)
    print("Summary     :", summary_json_path)

    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model_name_or_path",
        type=str,
        required=True,
    )
    parser.add_argument(
        "--files",
        nargs="+",
        required=True,
    )
    parser.add_argument(
        "--max_seq_length",
        type=int,
        default=16384,
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default="outputs/token_length_audit",
    )

    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name_or_path,
        trust_remote_code=True,
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_summaries = []

    for file in args.files:
        summary = analyze_file(
            tokenizer=tokenizer,
            file_path=Path(file),
            max_seq_length=args.max_seq_length,
            out_dir=out_dir,
        )

        all_summaries.append(summary)

    combined_summary_path = out_dir / "combined_summary.json"

    with combined_summary_path.open("w", encoding="utf-8") as f:
        json.dump(all_summaries, f, ensure_ascii=False, indent=2)

    print()
    print("=" * 80)
    print("Combined summary saved:", combined_summary_path)
    print("=" * 80)


if __name__ == "__main__":
    main()