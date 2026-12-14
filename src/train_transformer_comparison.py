"""Prepare and train the independent seed-42, eight-run Transformer comparison.

Reuses train_transformer_pytorch.py. The original TensorFlow baseline and
INC/SUB workflows are not imported or modified.
"""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from train_transformer_pytorch import MODELS, load_splits, normalize

PROJECT = Path(__file__).resolve().parents[1]
BACKBONES = ("deberta-v3-small", "deberta-v3-base", "roberta-base", "roberta-large")
INPUTS = ("qonly", "qproduct")
REVISIONS = {
    "deberta-v3-small": "a36c739020e01763fe789b4b85e2df55d6180012",
    "deberta-v3-base": "8ccc9b6f36199bec6961081d44eb72fb3f7353f3",
    "roberta-base": "e2da8e2f811d1448a5b465c236feacd80ffbac7b",
    "roberta-large": "722cf37b1afa9454edce342e7895e588b6ff1d59",
}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def prepare_data(raw_dir, data_dir, biased=False):
    """Build the Section 2 split: stratified 70% train, 15% validation, 15% test.

    If biased=True, negative examples come from Non-humorous-biased.csv. The
    unbiased test is the shared evaluation set for cross-dataset runs.
    """
    from sklearn.model_selection import train_test_split

    files = {"Humorous.csv": "1", "Non-humorous-biased.csv" if biased else "Non-humorous-unbiased.csv": "0"}
    if not all((raw_dir / name).is_file() for name in files):
        subprocess.run([sys.executable, str(PROJECT / "src/download_data.py"), "--dest", str(raw_dir)], check=True)
    sources = {name: sha256(raw_dir / name) for name in files}
    marker = data_dir / "preparation.json"
    if data_dir.exists():
        if not marker.is_file():
            raise ValueError(f"Existing split has no preparation record: {data_dir}; use a new --data-dir")
        saved = read_json(marker)
        if saved["raw_sha256"] != sources:
            raise ValueError("Raw data changed; existing prepared splits will not be overwritten")
        splits, hashes = load_splits(data_dir)
        if hashes != saved["csv_sha256"]:
            raise ValueError("Prepared CSVs changed")
        # The methodology (Section 2.1) fixes a 70/15/15 split. An existing
        # directory built with a different policy (the committed one used
        # GroupShuffleSplit 60/20/20) would silently contradict the paper, so
        # make the mismatch explicit instead of reusing it.
        policy = saved.get("split_policy", "")
        if "70/15/15" not in policy:
            raise ValueError(
                f"{data_dir} was prepared with '{policy}', not the Section 2.1 70/15/15 policy. "
                "Point --data-dir at a fresh directory (e.g. data/transformer_comparison/splits_70_15_15) "
                "and re-run --prepare-only."
            )
        return saved

    pairs, labels = {}, {}
    removed_empty = duplicates = 0
    for filename, label in files.items():
        with (raw_dir / filename).open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if not {"question", "product_description"} <= set(reader.fieldnames or []):
                raise ValueError(f"{filename}: missing question/product_description")
            for row in reader:
                q = (row["question"] or "").strip()
                p = (row["product_description"] or "").strip()
                if not q or not p:
                    removed_empty += 1
                    continue
                key = (normalize(q), normalize(p))
                labels.setdefault(key, set()).add(label)
                if (key, label) in pairs:
                    duplicates += 1
                else:
                    pairs[key, label] = {"question": q, "product_description": p,
                                         "product_group": normalize(p), "label": label}

    conflicting = {key for key, values in labels.items() if len(values) > 1}
    rows = [row for (key, _), row in pairs.items() if key not in conflicting]
    labels = [row["label"] for row in rows]
    # 15% test, then 15/85 of the remainder is validation: 70/15/15 overall.
    train_val_idx, test_idx = train_test_split(
        range(len(rows)), test_size=0.15, random_state=42, stratify=labels,
    )
    train_idx, val_idx = train_test_split(
        train_val_idx, test_size=0.15 / 0.85, random_state=42,
        stratify=[labels[i] for i in train_val_idx],
    )
    indices = {"train": list(train_idx), "validation": list(val_idx), "test": list(test_idx)}
    data_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".comparison-data-", dir=data_dir.parent) as temporary:
        staging = Path(temporary) / "splits"
        staging.mkdir()
        for split, chosen in indices.items():
            with (staging / f"{split}.csv").open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=("question", "product_description", "product_group", "label"))
                writer.writeheader()
                writer.writerows(rows[i] for i in chosen)
        checked, hashes = load_splits(staging)
        record = {"raw_sha256": sources, "csv_sha256": hashes,
                  "dataset": "biased" if biased else "unbiased",
                  "split_policy": "stratified row split seed 42; 70/15/15 train/validation/test",
                  "normalization": "NFKC, casefold, collapse whitespace",
                  "cleaning": {"empty_rows_removed": removed_empty, "duplicate_labeled_pairs_removed": duplicates,
                               "conflicting_question_product_pairs_removed": len(conflicting)},
                  "rows": {s: len(r) for s, r in checked.items()}}
        (staging / "preparation.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        staging.rename(data_dir)
    return record


def prepare_models(models_dir, offline):
    """Download pinned public checkpoints, or validate the supplied local cache."""
    snapshots = {}
    for name in BACKBONES:
        directory = models_dir / name
        source_path = directory / "comparison_source.json"
        if not offline:
            from huggingface_hub import list_repo_files, snapshot_download
            files = set(list_repo_files(MODELS[name], revision=REVISIONS[name]))
            weight = "model.safetensors" if "model.safetensors" in files else "pytorch_model.bin"
            if weight not in files:
                raise ValueError(f"No supported pretrained weights for {name}")
            snapshot_download(repo_id=MODELS[name], revision=REVISIONS[name], local_dir=str(directory),
                              allow_patterns=[weight, "config.json", "tokenizer.json", "tokenizer_config.json",
                                              "special_tokens_map.json", "added_tokens.json", "spm.model", "vocab.json", "merges.txt"])
            source = {"repo_id": MODELS[name], "revision": REVISIONS[name],
                      "files_sha256": {p.name: sha256(p) for p in directory.iterdir()
                                       if p.is_file() and p.name != source_path.name}}
            source_path.write_text(json.dumps(source, indent=2) + "\n", encoding="utf-8")
        if not (directory / "config.json").is_file() or not any((directory / p).is_file() for p in ("model.safetensors", "pytorch_model.bin")):
            raise ValueError(f"Missing local pretrained checkpoint: {directory}; run --prepare-only with network access first")
        config = read_json(directory / "config.json")
        expected_type = "roberta" if name.startswith("roberta") else "deberta-v2"
        if config["model_type"] != expected_type:
            raise ValueError(f"Wrong pretrained model family: {directory}")
        if source_path.exists():
            source = read_json(source_path)
            if source.get("repo_id") != MODELS[name] or source.get("revision") != REVISIONS[name]:
                raise ValueError(f"Pretrained cache does not match the pinned {name} snapshot")
            for filename, digest in source["files_sha256"].items():
                if sha256(directory / filename) != digest:
                    raise ValueError(f"Changed pretrained file: {directory / filename}")
        else:
            source = {"repo_id": None, "revision": None, "source": "user-supplied local checkpoint"}
        from transformers import AutoTokenizer
        AutoTokenizer.from_pretrained(directory, local_files_only=True, use_fast=False)
        snapshots[name] = source
    return snapshots


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare-only", action="store_true", help="Prepare data and model downloads on a network-enabled machine")
    mode.add_argument("--train-only", action="store_true", help="Use prepared data and local pretrained models without network access")
    parser.add_argument("--raw-dir", type=Path, default=PROJECT / "data/transformer_comparison/raw")
    parser.add_argument("--data-dir", type=Path, default=PROJECT / "data/transformer_comparison/splits")
    parser.add_argument("--models-dir", type=Path, default=PROJECT / "saved_models/comparison_pretrained")
    parser.add_argument("--output", type=Path, default=PROJECT / "results/transformer_comparison")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--precision", choices=("auto", "bf16", "fp16", "fp32"), default="auto",
                        help="auto -> bf16 on the H800 Tensor Cores; fp32 for a bit-exact reproduction")
    parser.add_argument("--allow_cpu", action="store_true",
                        help="Permit CPU execution (off by default: refuse silent CPU fallback)")
    parser.add_argument("--no_tf32", action="store_true", help="Disable TF32 matmuls")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44],
                        help="Seeds to train (default 42 43 44 to match the reported mean ± SD)")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size) < 1:
        parser.error("epochs and batch size must be positive")
    if len(set(args.seeds)) != len(args.seeds) or not args.seeds:
        parser.error("seeds must be a non-empty list of distinct integers")
    os.environ["USE_TF"], os.environ["USE_TORCH"] = "0", "1"
    os.environ["HF_HUB_OFFLINE"] = "1" if args.train_only else "0"
    os.environ["TRANSFORMERS_OFFLINE"] = "1" if args.train_only else "0"
    if args.train_only:
        preparation = read_json(args.data_dir / "preparation.json")
        splits, hashes = load_splits(args.data_dir)
        if hashes != preparation["csv_sha256"]:
            parser.error("Prepared CSV hashes changed")
    else:
        preparation = prepare_data(args.raw_dir, args.data_dir)
    snapshots = prepare_models(args.models_dir, args.train_only)
    print("Shared split:", json.dumps(preparation["rows"]), flush=True)
    if args.prepare_only:
        print("Preparation complete. Run the same entry point with --train-only on the compute node.", flush=True)
        return
    import torch
    import transformers
    from gpu_utils import GPUUnavailableError, configure_torch

    try:
        device = configure_torch(args.device, allow_cpu=args.allow_cpu,
                                 allow_tf32=not args.no_tf32)
    except GPUUnavailableError as error:
        parser.exit(1, f"[gpu] {error}\n")
    args.output.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output / "comparison.json"
    record = {"format": "independent_transformer_comparison_v2", "seeds": list(args.seeds),
              "models": list(BACKBONES), "inputs": list(INPUTS), "data": preparation,
              "data_dir": os.path.relpath(args.data_dir.resolve(), args.output.resolve()),
              "epochs": args.epochs, "batch_size": args.batch_size, "device": device,
              "precision": args.precision, "tf32": not args.no_tf32,
              "torch": torch.__version__, "transformers": transformers.__version__,
              "model_sources": snapshots}
    if manifest_path.exists() and read_json(manifest_path) != record:
        parser.error("Existing comparison settings differ; use a new --output directory")
    if not manifest_path.exists():
        manifest_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    from evaluate_transformer_results import verify_comparison_run
    seeds = record["seeds"]
    for name in BACKBONES:
        for input_type in INPUTS:
            for seed in seeds:
                folder = args.output / f"{name}_{input_type}_seed{seed}"
                if folder.exists():
                    try:
                        verify_comparison_run(folder, record, name, input_type, args.data_dir, seed)
                    except (OSError, ValueError, KeyError) as error:
                        raise ValueError(f"Incomplete or changed run: {folder}. Preserve it and use a new --output; {error}") from error
                    print("Verified completed run; reused:", folder.name, flush=True)
                    continue
                command = [sys.executable, str(PROJECT / "src/train_transformer_pytorch.py"),
                           "--data-dir", str(args.data_dir), "--model", name, "--model-path", str(args.models_dir / name),
                           "--input", input_type, "--seed", str(seed), "--epochs", str(args.epochs),
                           "--batch-size", str(args.batch_size), "--max-length", "128", "--lr", "2e-5",
                           "--precision", args.precision, "--fixed-padding",
                           "--gradient-checkpointing", "off",
                           "--device", device, "--output", str(folder)]
                if args.allow_cpu:
                    command.append("--allow_cpu")
                environment = {**os.environ, "USE_TF": "0", "USE_TORCH": "1", "PYTHONUTF8": "1",
                               "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
                print(f"Training: {name} | {input_type} | seed {seed}", flush=True)
                subprocess.run(command, env=environment, check=True)
                verify_comparison_run(folder, record, name, input_type, args.data_dir, seed)
    biased_dir = args.data_dir.parent / "biased_splits"
    biased = prepare_data(args.raw_dir, biased_dir, biased=True)
    # Train on biased data and score the shared unbiased test (Section 3.2.2).
    # The comparison table includes every backbone, so the transfer test does too.
    for name in BACKBONES:
        for seed in seeds:
            folder = args.output / f"{name}_qproduct_biasedtrain_seed{seed}"
            if folder.exists():
                print("Verified completed cross-dataset run; reused:", folder.name, flush=True)
                continue
            command = [sys.executable, str(PROJECT / "src/train_transformer_pytorch.py"),
                       "--data-dir", str(biased_dir), "--model", name, "--model-path", str(args.models_dir / name),
                       "--input", "qproduct", "--seed", str(seed), "--epochs", str(args.epochs),
                       "--batch-size", str(args.batch_size), "--max-length", "128", "--lr", "1e-5",
                       "--precision", args.precision, "--fixed-padding",
                       "--gradient-checkpointing", "off",
                       "--device", device, "--output", str(folder),
                       "--eval-data-dir", str(args.data_dir)]
            if args.allow_cpu:
                command.append("--allow_cpu")
            print(f"Cross-dataset: biased train -> unbiased test | {name} | seed {seed}", flush=True)
            subprocess.run(command, env=environment, check=True)
    print("All seeds completed. Generate the mean ± SD table with:", flush=True)
    print("Biased preparation:", json.dumps(biased["rows"]), flush=True)
    print(f'python src/evaluate_transformer_results.py --runs-root "{args.output}"', flush=True)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        sys.exit(f"Comparison stopped: {error}")
