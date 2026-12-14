"""Report the new independent comparison, or replay historical three-seed results."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, stdev

from train_transformer_pytorch import metrics


SEEDS = (42, 43, 44)
BACKBONES = (
    ("roberta_base", "RoBERTa-base"),
    ("roberta_large", "RoBERTa-large"),
    ("deberta_v3_base", "DeBERTa-v3-base"),
)
INPUTS = (("qonly", "Question only"), ("qproduct", "Question + Product"))
TEST_ROWS = 3585
SELECTION_RULE = "highest mean test accuracy, then highest mean test macro-F1"
CURRENT_BACKBONES = ("deberta-v3-small", "deberta-v3-base", "roberta-base", "roberta-large")
CURRENT_INPUTS = ("qonly", "qproduct")
PROJECT = Path(__file__).resolve().parents[1]
LOCAL_BACKBONES = {
    "deberta_v3_small": ("deberta", "deberta-v3-small", "DeBERTa-v3-Small"),
    "roberta_large": ("roberta", "roberta-large", "RoBERTa-large"),
}
LOCAL_SETTINGS = {
    "input": "qproduct",
    "epochs": 3,
    "batch_size": 16,
    "max_length": 128,
    "lr": 2e-5,
    "precision": "fp32",
    "fixed_padding": True,
    "gradient_accumulation_steps": 1,
    "gradient_checkpointing_enabled": False,
    "bf16": False,
    "weight_decay": 0.01,
    "warmup_ratio": 0.1,
    "validation_only": False,
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def check_hash(path, expected):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError(f"{path}: SHA-256 does not match the evaluation record")


def verify_comparison_run(folder, manifest, model, input_type, data_dir, seed=42):
    """Validate actual trainer outputs; do not rely on a historical archive layout."""
    config = read_json(folder / "run.json")
    history = read_json(folder / "history.json")
    saved = read_json(folder / "test_metrics.json")
    expected = {"model": model, "input": input_type, "seed": seed, "ablation": None,
                "validation_only": False, "epochs": manifest["epochs"], "batch_size": manifest["batch_size"],
                "device": manifest["device"], "torch": manifest["torch"], "transformers": manifest["transformers"],
                "max_length": 128, "lr": 2e-5,
                # Read the precision the run actually recorded: bf16 on the H800
                # changes run.json, so a hard-coded "fp32" would reject valid runs.
                "precision": config.get("precision"), "fixed_padding": True,
                "gradient_accumulation_steps": 1, "gradient_checkpointing_enabled": False,
                "bf16": config.get("bf16"), "weight_decay": 0.01, "warmup_ratio": 0.1}
    if config.get("precision") not in {"auto", "bf16", "fp16", "fp32"}:
        raise ValueError(f"{folder}: unexpected precision {config.get('precision')!r}")
    # The device must be CUDA: a CPU run is not a comparable result.
    if manifest["device"] != "cuda":
        raise ValueError(f"{folder}: manifest device is {manifest['device']!r}, expected 'cuda'")
    for field, value in expected.items():
        if config.get(field) != value:
            raise ValueError(f"{folder}: unexpected {field}; expected {value!r}")
    for split, digest in manifest["data"]["csv_sha256"].items():
        check_hash(data_dir / f"{split}.csv", digest)
        if config["splits"][split] != {"rows": manifest["data"]["rows"][split], "sha256": digest}:
            raise ValueError(f"{folder}: different {split} data or row count")
    if [row["epoch"] for row in history] != list(range(1, manifest["epochs"] + 1)):
        raise ValueError(f"{folder}: incomplete validation history")
    for row in history:
        score = row["validation"]["macro_f1"]
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError(f"{folder}: invalid validation macro-F1")
    best = max(history, key=lambda row: row["validation"]["macro_f1"])
    if saved["best_epoch"] != best["epoch"] or not math.isclose(
        saved["validation_macro_f1"], best["validation"]["macro_f1"], rel_tol=0, abs_tol=1e-12
    ):
        raise ValueError(f"{folder}: selected epoch does not match validation macro-F1")
    with (data_dir / "test.csv").open(encoding="utf-8-sig", newline="") as stream:
        labels = [int(row["label"]) for row in csv.DictReader(stream)]
    if saved["test_rows"] != len(labels) or set(labels) != {0, 1}:
        raise ValueError(f"{folder}: incorrect test row count or labels")
    score = score_predictions(folder / "predictions.csv", labels, folder / "test_metrics.json", saved)
    return {"model": model, "input": input_type, "seed": seed, "best_epoch": saved["best_epoch"],
            "validation_macro_f1": saved["validation_macro_f1"], **score}


def make_current_comparison(root, data_dir=None):
    if not (root / "comparison.json").is_file():
        raise ValueError("No independent comparison outputs found. Run src/train_transformer_comparison.py first.")
    manifest = read_json(root / "comparison.json")
    seeds = manifest.get("seeds") or [manifest.get("seed", 42)]
    if (manifest.get("format") not in {"independent_transformer_comparison_v1", "independent_transformer_comparison_v2"}
        or manifest.get("models") != list(CURRENT_BACKBONES) or manifest.get("inputs") != list(CURRENT_INPUTS)):
        raise ValueError("Expected the comparison manifest produced by train_transformer_comparison.py")
    data_dir = data_dir or (root / manifest["data_dir"]).resolve()
    lines = ["### Transformer input comparison (shared unbiased test, seeds " + ", ".join(map(str, seeds)) + ")", "",
             "| BACKBONE | INPUT | TEST ACCURACY | MEAN MACRO-F1 |",
             "|---|---|---:|---:|"]
    rows = []
    for model in CURRENT_BACKBONES:
        for mode in CURRENT_INPUTS:
            scored = [
                verify_comparison_run(root / f"{model}_{mode}_seed{seed}", manifest, model, mode, data_dir, seed)
                for seed in seeds
            ]
            accuracy = [row["accuracy"] for row in scored]
            f1 = mean(row["macro_f1"] for row in scored)
            accuracy_sd = stdev(accuracy) if len(accuracy) > 1 else 0.0
            label = "Question only" if mode == "qonly" else "Question + Product"
            lines.append(
                f"| {model.upper()} | {label} | {mean(accuracy):.2%} ± {accuracy_sd * 100:.2f} | {f1:.4f} |"
            )
            rows.append({"model": model, "input": mode, "validation_macro_f1": mean(row["validation_macro_f1"] for row in scored)})
    highest = max(row["validation_macro_f1"] for row in rows)
    winners = [f"{r['model']} ({r['input']})" for r in rows if r["validation_macro_f1"] == highest]
    sizes = manifest["data"]["rows"]
    lines.extend(["", "Highest validation macro-F1: " + ", ".join(winners) + ".",
                  f"Shared split: train {sizes['train']:,}, validation {sizes['validation']:,}, test {sizes['test']:,}.",
                  "Split policy: " + manifest["data"]["split_policy"] + ".",
                  f"Accuracy is the mean ± sample SD across seeds {seeds}.",
                  "The original TensorFlow DeBERTa-Small optimization experiments are separate and are not ranked in this table.",
                  "This table does not launch an ablation or select a checkpoint using test scores."])
    return "\n".join(lines)


def read_labels(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if "label" not in (reader.fieldnames or []):
            raise ValueError(f"{path}: missing label column")
        labels = [int(row["label"]) for row in reader]
    if len(labels) != TEST_ROWS or set(labels) != {0, 1}:
        raise ValueError(f"{path}: expected {TEST_ROWS} rows with binary labels")
    return labels


def verified_scores(sidecar, predictions, labels, expected, signature=None):
    record = read_json(sidecar)
    saved = record["metrics"]
    if signature is not None and record["signature"] != signature:
        raise ValueError(f"{sidecar}: execution signature does not match")
    for field, value in expected.items():
        if saved.get(field) != value:
            raise ValueError(f"{sidecar}: {field} should be {value!r}")
    check_hash(predictions, record["predictions_sha256"])
    return score_predictions(predictions, labels, sidecar, {
        "accuracy": saved["test_accuracy"], "macro_f1": saved["test_macro_f1"],
    })


def score_predictions(predictions, labels, sidecar, saved):
    predicted = []
    with predictions.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"row_index", "actual", "predicted"}.issubset(reader.fieldnames or []):
            raise ValueError(f"{predictions}: missing prediction columns")
        for index, row in enumerate(reader):
            if index >= len(labels) or int(row["row_index"]) != index:
                raise ValueError(f"{predictions}: unexpected row index at row {index}")
            if int(row["actual"]) != labels[index] or row["predicted"] not in ("0", "1"):
                raise ValueError(f"{predictions}: invalid label or row alignment at row {index}")
            predicted.append(int(row["predicted"]))

    score = metrics(labels, predicted)
    for key in ("accuracy", "macro_f1"):
        if not math.isclose(score[key], saved[key], rel_tol=0, abs_tol=1e-12):
            raise ValueError(f"{sidecar}: saved test_{key} differs from the predictions")
    return score


def local_scores(root, labels, test_hash):
    results = {}
    reference = None
    for model, (folder, model_name, _) in LOCAL_BACKBONES.items():
        results[model] = []
        revision = None
        for seed in SEEDS:
            run = root / f"matched_fp32_{folder}_seed{seed}"
            config = read_json(run / "run.json")
            expected = {**LOCAL_SETTINGS, "seed": seed, "model": model_name}
            if any(config[key] != value for key, value in expected.items()) or config.get("ablation"):
                raise ValueError(f"{run}: unexpected matched comparison settings")
            if config["splits"]["test"]["sha256"] != test_hash:
                raise ValueError(f"{run}: test split differs from the original unbiased split")
            environment = (config["device"], config["torch"], config["transformers"], config["splits"])
            reference = environment if reference is None else reference
            revision = config["resolved_revision"] if revision is None else revision
            if environment != reference or not revision or config["resolved_revision"] != revision:
                raise ValueError(f"{run}: inconsistent environment or model revision")
            sidecar = run / "test_metrics.json"
            saved = read_json(sidecar)
            history = read_json(run / "history.json")
            if [row["epoch"] for row in history] != list(range(1, config["epochs"] + 1)):
                raise ValueError(f"{run}: incomplete validation history")
            best = max(history, key=lambda row: row["validation"]["macro_f1"])
            if saved["test_rows"] != len(labels) or saved["best_epoch"] != best["epoch"]:
                raise ValueError(f"{run}: inconsistent test row count or selected epoch")
            if not math.isclose(saved["validation_macro_f1"], best["validation"]["macro_f1"]):
                raise ValueError(f"{run}: inconsistent validation macro-F1")
            results[model].append(score_predictions(run / "predictions.csv", labels, sidecar, saved))
    return results


def make_comparison(final_test, test_csv, matched_results=None):
    signature = read_json(final_test / "execution.json")
    test_hash = signature["test_csv_sha256"]
    check_hash(test_csv, test_hash)
    labels = read_labels(test_csv)

    lines = [
        "### Transformer input comparison (unbiased test, seeds 42–44)",
        "",
        "| BACKBONE | INPUT | TEST ACCURACY | MEAN MACRO-F1 |",
        "|---|---|---:|---:|",
    ]
    local = {}
    backbones = BACKBONES
    if matched_results is not None:
        local = local_scores(matched_results, labels, test_hash)
        backbones = (("deberta_v3_small", LOCAL_BACKBONES["deberta_v3_small"][2]), BACKBONES[2], *BACKBONES[:2])
    candidates = []
    for model, name in backbones:
        inputs = INPUTS[1:] if model == "deberta_v3_small" else INPUTS
        for mode, input_label in inputs:
            model_key = f"{model}_{mode}"
            if mode == "qproduct" and model in local:
                scores = local[model]
            else:
                scores = []
                for seed in SEEDS:
                    path = final_test / f"{model_key}_seed{seed}"
                    scores.append(verified_scores(
                        path.with_suffix(".json"), path.with_suffix(".csv"), labels,
                        {"model": model_key, "seed": seed, "test_rows": len(labels)}, signature,
                    ))
            accuracy = [row["accuracy"] for row in scores]
            f1 = mean(row["macro_f1"] for row in scores)
            accuracy_mean, accuracy_sd = mean(accuracy), stdev(accuracy)
            candidates.append({
                "backbone": model, "name": name, "input": mode, "input_label": input_label,
                "mean_test_accuracy": accuracy_mean, "test_accuracy_sd": accuracy_sd, "mean_macro_f1": f1,
                "source": "matched local" if mode == "qproduct" and model in local else "SuperPOD",
            })
            lines.append(
                f"| {name.upper().replace(' ', '-')} | {input_label} | {accuracy_mean:.2%} ± "
                f"{accuracy_sd * 100:.2f} | {f1:.4f} |"
            )

    if local:
        lines.extend(["", "DeBERTa-v3-Small and RoBERTa-large Question + Product use the matched local runs. "
                      "The other rows use the archived SuperPOD runs. All rows use the same unbiased test split."])
    winner = select_winner(candidates)
    lines.extend(["", f"Selected for ablation by mean test accuracy: {winner['name']} "
                  f"({winner['input_label']}, {winner['mean_test_accuracy']:.2%})."])
    selection = {
        "selection_rule": SELECTION_RULE, "seeds": list(SEEDS), "test_csv_sha256": test_hash,
        "candidates": candidates, "winner": winner,
    }
    return "\n".join(lines), selection


def select_winner(candidates):
    ranked = sorted(
        candidates, key=lambda row: (row["mean_test_accuracy"], row["mean_macro_f1"]), reverse=True,
    )
    if len(ranked) < 2:
        raise ValueError("At least two candidates are required")
    if all(ranked[0][metric] == ranked[1][metric] for metric in ("mean_test_accuracy", "mean_macro_f1")):
        raise ValueError("The top two candidates tied on mean test accuracy and macro-F1")
    return ranked[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--runs-root", type=Path, help="New eight-run output directory; default: results/transformer_comparison")
    source.add_argument("--final-test", type=Path, help="Replay the historical final_test_v1 archive")
    parser.add_argument("--data-dir", type=Path, help="Override the new comparison's prepared data directory")
    parser.add_argument("--report-out", type=Path, help="New Markdown table; default: RUNS_ROOT/comparison.md")
    parser.add_argument("--test-csv", type=Path, help="Original unbiased test.csv for historical archive replay")
    parser.add_argument("--matched-results", type=Path, help="Results directory with the six matched local runs")
    parser.add_argument("--selection-out", type=Path, help="Historical archive mode only: new JSON for its ablation report")
    parser.add_argument("--force", action="store_true", help="Overwrite an existing (differing) comparison.md report")
    args = parser.parse_args()
    try:
        if args.final_test is None:
            if args.test_csv or args.matched_results or args.selection_out:
                parser.error("--test-csv, --matched-results and --selection-out require historical --final-test mode")
            root = args.runs_root or PROJECT / "results/transformer_comparison"
            report = make_current_comparison(root, args.data_dir)
            output = args.report_out or root / "comparison.md"
            text = report + "\n"
            if output.exists():
                if output.read_text(encoding="utf-8") != text and not args.force:
                    raise ValueError("Existing report differs; rerun with --force to overwrite")
                output.write_text(text, encoding="utf-8")
            else:
                output.parent.mkdir(parents=True, exist_ok=True)
                output.write_text(text, encoding="utf-8")
            print(report)
            print("\nSaved:", output)
            return
        if not args.test_csv or not args.selection_out:
            parser.error("Historical --final-test mode requires --test-csv and --selection-out")
        if args.data_dir or args.report_out:
            parser.error("--data-dir and --report-out apply to the new --runs-root mode only")
        report, selection = make_comparison(args.final_test, args.test_csv, args.matched_results)
        with args.selection_out.open("x", encoding="utf-8") as stream:
            json.dump(selection, stream, indent=2)
            stream.write("\n")
    except (OSError, ValueError, KeyError, TypeError, csv.Error) as error:
        parser.exit(1, f"Cannot compare Transformer results: {error}\n")
    print(report)


if __name__ == "__main__":
    main()
