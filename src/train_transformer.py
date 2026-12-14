import os
import gc
import argparse
import numpy as np
import pandas as pd
# Set TF_GPU_ALLOCATOR / OMP_NUM_THREADS *before* TensorFlow is imported:
# TF reads these at runtime init, so setting them inside main() would be too late.
import gpu_utils

gpu_utils.configure_runtime_environment()

import tensorflow as tf
from sklearn.model_selection import train_test_split
from transformer_model import DebertaPreprocessor, DebertaHumorModelFactory

# DeBERTa Run 1 (methodology summary table):
# DeBERTa-v3-Small cross-encoder, standard BCE, batch 32, AdamW lr=1e-5.
# No mixed precision and no cosine schedule on this run.
from gpu_utils import GPUUnavailableError, configure_tensorflow

# NOTE: the committed version of this file contained
#   tf.config.set_visible_devices([], 'GPU')
# which hid the H800 from TensorFlow. logs/job_881431.err proves that run
# executed on "platform Host" (CPU) even though Slurm allocated the GPU.
# gpu_utils.configure_tensorflow() now raises instead of silently using the CPU.

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def parse_arguments():
    parser = argparse.ArgumentParser(description="DeBERTa Run 1: BCE, batch 32, AdamW 1e-5")
    parser.add_argument("--data_dir", type=str, default=os.path.join(PROJECT_DIR, "data"))
    parser.add_argument("--output_dir", type=str, default=os.path.join(PROJECT_DIR, "saved_models"))
    parser.add_argument("--results_dir", type=str, default=os.path.join(PROJECT_DIR, "results"))
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--max_seq_length", type=int, default=128)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dataset", choices=("biased", "unbiased"), default="unbiased")
    parser.add_argument(
        "--allow_cpu", action="store_true",
        help="Permit CPU execution. Off by default so an H800 run cannot silently become a CPU run.",
    )
    parser.add_argument(
        "--mixed_precision", choices=("float32", "mixed_float16"), default="float32",
        help="Run 1 is the float32 protocol baseline; mixed_float16 is available for speed.",
    )
    return parser.parse_args()


def _load_split(data_dir, dataset):
    from pqa_data import load_pqa

    # Keep every released row. The report uses all 19,142 examples.
    return load_pqa(data_dir, dataset, dedup=False, drop_missing_title=False)


def train_pipeline():
    args = parse_arguments()
    if args.batch_size != 32:
        raise ValueError("DeBERTa Run 1 uses batch size 32")
    if not np.isclose(args.lr, 1e-5):
        raise ValueError("DeBERTa Run 1 uses AdamW learning rate 1e-5")

    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.results_dir, exist_ok=True)

    dataset_name = args.dataset
    print(f"Loading {dataset_name} PQA split for DeBERTa Run 1...")
    import random
    random.seed(args.seed)
    np.random.seed(args.seed)
    tf.keras.utils.set_random_seed(args.seed)
    try:
        configure_tensorflow(allow_cpu=args.allow_cpu, mixed_precision=args.mixed_precision)
    except GPUUnavailableError as error:
        raise SystemExit(f"[gpu] {error}")
    dataset = _load_split(args.data_dir, dataset_name)
    train_val, test_df = train_test_split(
        dataset, test_size=0.15, random_state=args.seed, stratify=dataset["label"]
    )
    train_df, val_df = train_test_split(
        train_val, test_size=0.1765, random_state=args.seed, stratify=train_val["label"]
    )
    print(f"Dataset Split Sizes: Train={len(train_df)} | Val={len(val_df)} | Test={len(test_df)}")

    preprocessor = DebertaPreprocessor(max_seq_length=args.max_seq_length)
    train_inputs = preprocessor.tokenize_pairs(train_df["question"].tolist(), train_df["title"].tolist())
    val_inputs = preprocessor.tokenize_pairs(val_df["question"].tolist(), val_df["title"].tolist())
    test_inputs = preprocessor.tokenize_pairs(test_df["question"].tolist(), test_df["title"].tolist())

    y_train = train_df["label"].values.astype(np.float32)
    y_val = val_df["label"].values.astype(np.float32)
    y_test = test_df["label"].values.astype(np.float32)

    factory = DebertaHumorModelFactory(max_seq_length=args.max_seq_length)
    # Text-only cross-encoder. INC/SUB stay zero-masked (Run 3 turns them on).
    model = factory.build_classifier(use_title=True, use_inc=False, use_sub=False)

    model.compile(
        optimizer=tf.keras.optimizers.AdamW(learning_rate=args.lr, weight_decay=0.01),
        loss=tf.keras.losses.BinaryCrossentropy(),
        metrics=[
            "accuracy",
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
        ],
    )

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=args.patience,
            restore_best_weights=True,
            verbose=1,
        )
    ]

    print(
        f"\nDeBERTa Run 1: standard BCE, AdamW lr={args.lr}, "
        f"batch={args.batch_size}, float32, {args.epochs} epoch budget..."
    )
    history = model.fit(
        train_inputs, y_train,
        validation_data=(val_inputs, y_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=callbacks,
        verbose=1,
    )

    print("\nEvaluating model on the Unbiased Test Set...")
    eval_results = model.evaluate(test_inputs, y_test, verbose=0)
    loss, acc, precision, recall = (float(v) for v in eval_results[:4])
    f1 = (2 * precision * recall) / (precision + recall + 1e-8)

    print(f"\n[SUCCESS] Final Trained Test Accuracy: {acc * 100:.2f}%")
    print(f"          Final F1-Score: {f1:.4f}")

    model_save_path = os.path.join(args.output_dir, "DeBERTa_v3_Run1_BCE.keras")
    model.save(model_save_path)
    print(f"Model saved to: {model_save_path}")

    results_df = pd.DataFrame([{
        "Model Name": "DeBERTa-v3-Small Run 1",
        "Dataset": f"{dataset_name.capitalize()}_PQA",
        "Test Accuracy (%)": round(acc * 100, 2),
        "F1-Score": round(f1, 4),
        "Precision": round(precision, 4),
        "Recall": round(recall, 4),
        "Test Loss": round(loss, 4),
        "Max Seq Length": args.max_seq_length,
        "Optimizer": f"AdamW (lr={args.lr}, decay=0.01, static)",
        "Loss Function": "Binary Crossentropy",
        "Batch Size": args.batch_size,
        "Precision Policy": "float32",
        "Epochs Trained": len(history.epoch),
        "Trainable Params": model.count_params(),
    }])
    excel_path = os.path.join(args.results_dir, "transformer_run1_results.xlsx")
    results_df.to_excel(excel_path, index=False, sheet_name="DeBERTa Run 1")
    from report_tables import append_deberta_run
    append_deberta_run(args.results_dir, run=1, accuracy_percent=acc * 100, f1=f1, dataset=dataset_name)
    print(f"Results successfully written to: {excel_path}")

    del model
    tf.keras.backend.clear_session()
    gc.collect()


if __name__ == "__main__":
    train_pipeline()
