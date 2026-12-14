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
from deberta_schedule import cosine_warmup_from_zero

# DeBERTa Run 2: unified cross-encoder, binary focal loss (gamma=2.0),
# batch 128 in float16, AdamW 1e-5 with linear warmup then cosine decay to 0.

# Run 2: fp16 + batch 128 is the Tensor-Core path on the H800. GPU setup runs in
# main() through gpu_utils, which refuses to fall back to the CPU silently.
from gpu_utils import GPUUnavailableError, configure_tensorflow


def parse_arguments():
    parser = argparse.ArgumentParser(description="DeBERTa Run 2: focal loss, batch 128, cosine warmup")
    parser.add_argument("--data_dir", type=str, default="./data")
    parser.add_argument("--output_dir", type=str, default="./saved_models")
    parser.add_argument("--results_dir", type=str, default="./results")
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-5, help="eta_max for AdamW")
    parser.add_argument("--max_seq_length", type=int, default=128)
    parser.add_argument("--patience", type=int, default=3, help="Early stopping patience (2-3)")
    parser.add_argument("--gamma", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dataset", choices=("biased", "unbiased"), default="unbiased")
    parser.add_argument(
        "--allow_cpu", action="store_true",
        help="Permit CPU execution. Off by default so an H800 run cannot silently become a CPU run.",
    )
    return parser.parse_args()


def train_pipeline():
    args = parse_arguments()
    if args.batch_size != 128:
        raise ValueError("DeBERTa Run 2 uses batch size 128 (float16)")
    if not np.isclose(args.lr, 1e-5):
        raise ValueError("DeBERTa Run 2 uses eta_max = 1e-5")
    if not np.isclose(args.gamma, 2.0):
        raise ValueError("Binary focal loss gamma is 2.0")

    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.results_dir, exist_ok=True)

    from pqa_data import load_pqa

    # Keep every released row. The report uses all 19,142 examples.
    dataset_name = args.dataset
    dataset = load_pqa(args.data_dir, dataset_name, dedup=False, drop_missing_title=False)

    import random
    random.seed(args.seed)
    np.random.seed(args.seed)
    tf.keras.utils.set_random_seed(args.seed)
    try:
        configure_tensorflow(allow_cpu=args.allow_cpu, mixed_precision="mixed_float16")
    except GPUUnavailableError as error:
        raise SystemExit(f"[gpu] {error}")

    train_val, test_df = train_test_split(dataset, test_size=0.15, random_state=args.seed, stratify=dataset["label"])
    train_df, val_df = train_test_split(train_val, test_size=0.1765, random_state=args.seed, stratify=train_val["label"])
    print(f"[INFO] Split sizes: Train={len(train_df)} | Val={len(val_df)} | Test={len(test_df)}")

    preprocessor = DebertaPreprocessor(max_seq_length=args.max_seq_length)
    train_inputs = preprocessor.tokenize_pairs(train_df["question"].tolist(), train_df["title"].tolist())
    val_inputs = preprocessor.tokenize_pairs(val_df["question"].tolist(), val_df["title"].tolist())
    test_inputs = preprocessor.tokenize_pairs(test_df["question"].tolist(), test_df["title"].tolist())

    y_train = train_df["label"].values.astype(np.float32)
    y_val = val_df["label"].values.astype(np.float32)
    y_test = test_df["label"].values.astype(np.float32)

    factory = DebertaHumorModelFactory(max_seq_length=args.max_seq_length)
    model = factory.build_classifier(use_title=True, use_inc=False, use_sub=False)

    steps_per_epoch = max(1, len(train_df) // args.batch_size)
    total_steps = steps_per_epoch * args.epochs
    lr_schedule = cosine_warmup_from_zero(args.lr, total_steps, warmup_ratio=0.1)
    loss_fn = tf.keras.losses.BinaryFocalCrossentropy(apply_class_balancing=False, gamma=args.gamma)

    model.compile(
        optimizer=tf.keras.optimizers.AdamW(learning_rate=lr_schedule, weight_decay=0.01),
        loss=loss_fn,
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
        f"[INFO] DeBERTa Run 2: focal gamma={args.gamma}, batch={args.batch_size}, "
        f"float16, eta_max={args.lr}, warmup+cosine->0, patience={args.patience}"
    )
    history = model.fit(
        train_inputs, y_train,
        validation_data=(val_inputs, y_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=callbacks,
        verbose=1,
    )

    eval_results = model.evaluate(test_inputs, y_test, verbose=0)
    loss, acc, precision, recall = (float(v) for v in eval_results[:4])
    f1 = (2 * precision * recall) / (precision + recall + 1e-8)

    print(f"\n[METRICS] Test Loss:     {loss:.4f}")
    print(f"[METRICS] Test Accuracy: {acc * 100:.2f}%")
    print(f"[METRICS] Precision:     {precision:.4f}")
    print(f"[METRICS] Recall:        {recall:.4f}")
    print(f"[METRICS] F1-Score:      {f1:.4f}\n")

    model_save_path = os.path.join(args.output_dir, "DeBERTa_v3_Run2_Focal.keras")
    model.save(model_save_path)
    print(f"[SAVED] Checkpoint: {model_save_path}")

    results_df = pd.DataFrame({
        "Model Name": ["DeBERTa-v3-Small Run 2"],
        "Dataset": [f"{dataset_name.capitalize()}_PQA"],
        "Test Accuracy (%)": [round(acc * 100, 2)],
        "F1-Score": [round(f1, 4)],
        "Precision": [round(precision, 4)],
        "Recall": [round(recall, 4)],
        "Test Loss": [round(loss, 4)],
        "Max Seq Length": [args.max_seq_length],
        "Optimizer": [f"AdamW (eta_max={args.lr}, warmup+cosine->0, decay=0.01)"],
        "Loss Function": [f"BinaryFocalCrossentropy(gamma={args.gamma})"],
        "Batch Size": [args.batch_size],
        "Precision Policy": ["mixed_float16"],
        "Epochs Trained": [len(history.epoch)],
        "Trainable Params": [model.count_params()],
    })
    results_df.to_csv(os.path.join(args.results_dir, "transformer_run2_results.csv"), index=False)
    from report_tables import append_deberta_run
    append_deberta_run(args.results_dir, run=2, accuracy_percent=acc * 100, f1=f1, dataset=dataset_name)
    try:
        results_df.to_excel(os.path.join(args.results_dir, "transformer_run2_results.xlsx"), index=False)
    except Exception:
        pass

    del model
    tf.keras.backend.clear_session()
    gc.collect()


if __name__ == "__main__":
    train_pipeline()
