#!/usr/bin/env python3
import argparse
import json
import random
import shutil
import subprocess
from pathlib import Path
from typing import Dict, List, Tuple


DATASETS = {
    "SR-2": {
        "minio_path": "local/clean-dataset/SR-2/final_train_sft_ready_clean_no_duplicate.jsonl",
        "raw_name": "sr-2-final_train_sft_ready_clean_no_duplicate.jsonl",
        "prefix": "sr-2",
    },
    "SR-4": {
        "minio_path": "local/clean-dataset/SR-4/train_sft_sr4_20K_clean.jsonl",
        "raw_name": "sr-4-train_sft_sr4_20K_clean.jsonl",
        "prefix": "sr-4",
    },
    "SR-5": {
        "minio_path": "local/clean-dataset/SR-5/ub-sr-05-train-sft-dataset-v1.jsonl",
        "raw_name": "sr-5-ub-sr-05-train-sft-dataset-v1.jsonl",
        "prefix": "sr-5",
    },
}


def run_command(cmd: List[str]) -> None:
    print(f"$ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)


def ensure_jsonl_valid(path: Path) -> int:
    """
    Validasi ringan: pastikan setiap line adalah JSON valid.
    Return jumlah row valid.
    """
    count = 0

    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()

            if not line:
                continue

            try:
                json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSON di {path} line {line_no}: {e}") from e

            count += 1

    return count


def read_jsonl_lines(path: Path) -> List[str]:
    lines = []

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")

            if line.strip():
                lines.append(line)

    return lines


def write_jsonl_lines(path: Path, lines: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    tmp_path = path.with_suffix(path.suffix + ".tmp")

    with tmp_path.open("w", encoding="utf-8") as f:
        for line in lines:
            f.write(line)
            f.write("\n")

    tmp_path.replace(path)


def split_lines(
    lines: List[str],
    train_ratio: float = 0.90,
    validate_ratio: float = 0.05,
) -> Tuple[List[str], List[str], List[str]]:
    total = len(lines)

    train_n = int(total * train_ratio)
    validate_n = int(total * validate_ratio)

    train_lines = lines[:train_n]
    validate_lines = lines[train_n : train_n + validate_n]
    test_lines = lines[train_n + validate_n :]

    return train_lines, validate_lines, test_lines


def download_from_minio(mc_bin: Path, source: str, dest: Path, force: bool) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)

    if dest.exists() and dest.stat().st_size > 0 and not force:
        print(f"[SKIP] Raw file sudah ada: {dest}", flush=True)
        return

    if dest.exists():
        dest.unlink()

    run_command([str(mc_bin), "cp", source, str(dest)])


def merge_and_shuffle(
    input_paths: List[Path],
    output_path: Path,
    seed: int,
) -> int:
    merged_lines = []

    for path in input_paths:
        print(f"[MERGE] Membaca {path}", flush=True)
        merged_lines.extend(read_jsonl_lines(path))

    rng = random.Random(seed)
    rng.shuffle(merged_lines)

    write_jsonl_lines(output_path, merged_lines)

    return len(merged_lines)


def main():
    parser = argparse.ArgumentParser(
        description="Download dataset SR dari MinIO, shuffle, split train/validate/test, lalu merge all SR."
    )

    parser.add_argument(
        "--project_dir",
        type=Path,
        default=Path.cwd(),
        help="Direktori project. Default: current working directory.",
    )
    parser.add_argument(
        "--mc",
        type=Path,
        default=None,
        help="Path binary mc. Default: <project_dir>/mc",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=3407,
        help="Seed shuffle agar hasil reproducible.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Download ulang raw file walaupun sudah ada.",
    )
    parser.add_argument(
        "--skip_json_validation",
        action="store_true",
        help="Lewati validasi JSONL untuk mempercepat proses.",
    )

    args = parser.parse_args()

    project_dir = args.project_dir.expanduser().resolve()
    data_dir = project_dir / "data"
    raw_dir = data_dir / "raw_minio"
    merged_dir = data_dir / "merged"

    mc_bin = args.mc.expanduser().resolve() if args.mc else project_dir / "mc"

    if not mc_bin.exists():
        raise FileNotFoundError(f"Binary mc tidak ditemukan: {mc_bin}")

    if not shutil.which(str(mc_bin)) and not mc_bin.exists():
        raise FileNotFoundError(f"mc tidak bisa dijalankan: {mc_bin}")

    print("=== CONFIG ===", flush=True)
    print(f"Project dir : {project_dir}", flush=True)
    print(f"Data dir    : {data_dir}", flush=True)
    print(f"Raw dir     : {raw_dir}", flush=True)
    print(f"Merged dir  : {merged_dir}", flush=True)
    print(f"mc binary   : {mc_bin}", flush=True)
    print(f"Seed        : {args.seed}", flush=True)
    print()

    split_outputs: Dict[str, Dict[str, Path]] = {}

    for team, cfg in DATASETS.items():
        print()
        print(f"=== Processing {team} ===", flush=True)

        raw_path = raw_dir / cfg["raw_name"]
        team_dir = data_dir / team
        prefix = cfg["prefix"]

        train_path = team_dir / f"{prefix}-sft-train-dataset.jsonl"
        validate_path = team_dir / f"{prefix}-sft-validate-dataset.jsonl"
        test_path = team_dir / f"{prefix}-sft-test-dataset.jsonl"

        print("=== Download from MinIO ===", flush=True)
        download_from_minio(
            mc_bin=mc_bin,
            source=cfg["minio_path"],
            dest=raw_path,
            force=args.force,
        )

        if not args.skip_json_validation:
            print("=== Validating JSONL ===", flush=True)
            valid_count = ensure_jsonl_valid(raw_path)
            print(f"[OK] {raw_path} valid JSONL rows: {valid_count}", flush=True)

        print("=== Reading raw JSONL ===", flush=True)
        lines = read_jsonl_lines(raw_path)
        print(f"Rows before shuffle: {len(lines)}", flush=True)

        print("=== Shuffle dataset team ===", flush=True)
        rng = random.Random(args.seed + hash(team) % 10_000)
        rng.shuffle(lines)

        print("=== Split 90% train, 5% validate, 5% test ===", flush=True)
        train_lines, validate_lines, test_lines = split_lines(lines)

        print(f"Train rows    : {len(train_lines)}", flush=True)
        print(f"Validate rows : {len(validate_lines)}", flush=True)
        print(f"Test rows     : {len(test_lines)}", flush=True)

        print("=== Writing split files ===", flush=True)
        write_jsonl_lines(train_path, train_lines)
        write_jsonl_lines(validate_path, validate_lines)
        write_jsonl_lines(test_path, test_lines)

        split_outputs[team] = {
            "train": train_path,
            "validate": validate_path,
            "test": test_path,
        }

        print(f"[DONE] {team}", flush=True)
        print(f"Train    : {train_path}", flush=True)
        print(f"Validate : {validate_path}", flush=True)
        print(f"Test     : {test_path}", flush=True)

    print()
    print("=== Merging all SR datasets ===", flush=True)

    merged_train_path = merged_dir / "all-sr-sft-train-dataset.jsonl"
    merged_validate_path = merged_dir / "all-sr-sft-validate-dataset.jsonl"
    merged_test_path = merged_dir / "all-sr-sft-test-dataset.jsonl"

    train_count = merge_and_shuffle(
        input_paths=[split_outputs[t]["train"] for t in DATASETS.keys()],
        output_path=merged_train_path,
        seed=args.seed + 100,
    )

    validate_count = merge_and_shuffle(
        input_paths=[split_outputs[t]["validate"] for t in DATASETS.keys()],
        output_path=merged_validate_path,
        seed=args.seed + 200,
    )

    test_count = merge_and_shuffle(
        input_paths=[split_outputs[t]["test"] for t in DATASETS.keys()],
        output_path=merged_test_path,
        seed=args.seed + 300,
    )

    print()
    print("=== FINAL SUMMARY ===", flush=True)

    for team in DATASETS.keys():
        print(f"{team}:", flush=True)
        print(f"  train    : {split_outputs[team]['train']}", flush=True)
        print(f"  validate : {split_outputs[team]['validate']}", flush=True)
        print(f"  test     : {split_outputs[team]['test']}", flush=True)

    print("Merged:", flush=True)
    print(f"  train    : {merged_train_path} ({train_count} rows)", flush=True)
    print(f"  validate : {merged_validate_path} ({validate_count} rows)", flush=True)
    print(f"  test     : {merged_test_path} ({test_count} rows)", flush=True)

    print()
    print("All done.", flush=True)


if __name__ == "__main__":
    main()