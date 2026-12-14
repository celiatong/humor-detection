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

# DeBERTa Run 3: cross-encoder [CLS] concatenated with precomputed INC (scalar)
# and SUB (64-d LSTM) features, two-layer fusion MLP, focal loss, batch 128
# float16, AdamW eta_max=1e-5, warmup then cosine decay to zero.

# Run 3: fp16 + batch 128 is the Tensor-Core path on the H800. GPU setup runs in
# main() through gpu_utils, which refuses to fall back to the CPU silently.
from gpu_utils import GPUUnavailableError, configure_tensorflow

MAX_VOCAB = 10000
AUX_SEQ_LEN = 50
EMB_DIM = 300


def parse_arguments():
    parser = argparse.ArgumentParser(description="DeBERTa Run 3: fusion MLP + focal loss")
    parser.add_argument("--data_dir", type=str, default="./data")
    parser.add_argument("--output_dir", type=str, default="./saved_models")
    parser.add_argument("--results_dir", type=str, default="./results")
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--max_seq_length", type=int, default=128)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--gamma", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dataset", choices=("biased", "unbiased"), default="unbiased")
    parser.add_argument(
        "--allow_cpu", action="store_true",
        help="Permit CPU execution. Off by default so an H800 run cannot silently become a CPU run.",
    )
    return parser.parse_args()


class ExperimentConfig:
    """Adapter so AuxFeatureBuilder can reuse the baseline's config shape."""

    def __init__(self, data_dir, output_dir, max_seq_length=AUX_SEQ_LEN,
                 max_vocab_size=MAX_VOCAB, embedding_dim=EMB_DIM):
        self.data_dir = data_dir
        self.saved_models_dir = output_dir
        self.max_seq_length = max_seq_length
        self.max_vocab_size = max_vocab_size
        self.embedding_dim = embedding_dim


def train_pipeline():
    args = parse_arguments()
    if args.batch_size != 128:
        raise ValueError("DeBERTa Run 3 uses batch size 128 (float16)")
    if not np.isclose(args.lr, 1e-5):
        raise ValueError("DeBERTa Run 3 uses eta_max = 1e-5")
    if not np.isclose(args.gamma, 2.0):
        raise ValueError("Binary focal loss gamma is 2.0")

    import random
    random.seed(args.seed)
    np.random.seed(args.seed)
    tf.keras.utils.set_random_seed(args.seed)
    try:
        configure_tensorflow(allow_cpu=args.allow_cpu, mixed_precision="mixed_float16")
    except GPUUnavailableError as error:
        raise SystemExit(f"[gpu] {error}")

    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.results_dir, exist_ok=True)

    from pqa_data import load_pqa

    # Keep every released row. The report uses all 19,142 examples.
    dataset_name = args.dataset
    dataset = load_pqa(args.data_dir, dataset_name, dedup=False, drop_missing_title=False)

    train_val, test_df = train_test_split(dataset, test_size=0.15, random_state=args.seed, stratify=dataset["label"])
    train_df, val_df = train_test_split(train_val, test_size=0.1765, random_state=args.seed, stratify=train_val["label"])
    print(f"[INFO] Split sizes: Train={len(train_df)} | Val={len(val_df)} | Test={len(test_df)}")

    # Tokenize before the auxiliary models. Their predict() calls clear the
    # Keras session, which deletes this SentencePiece resource
    # ("SentencepieceResource does not exist" on the next tokenize).
    preprocessor = DebertaPreprocessor(max_seq_length=args.max_seq_length)
    tokenized = {
        name: preprocessor.tokenize_pairs(frame["question"].tolist(), frame["title"].tolist())
        for name, frame in (("train", train_df), ("val", val_df), ("test", test_df))
    }
    del preprocessor

    # Real, trained, frozen INC/SUB encoders (shared with the classical
    # baselines via aux_features). The old _build_extractors() returned
    # randomly-initialised networks, so Run 3's fusion features were noise.
    from tensorflow.keras.preprocessing.text import Tokenizer
    from aux_features import AuxFeatureBuilder

    tokenizer = Tokenizer(num_words=MAX_VOCAB, oov_token="<unk>")
    tokenizer.fit_on_texts(train_df["question"].tolist() + train_df["title"].tolist())
    builder = AuxFeatureBuilder(
        ExperimentConfig(args.data_dir, args.output_dir), tokenizer.word_index, seed=args.seed
    )
    builder.train_inc(train_df["question"].tolist(), train_df["title"].tolist())
    builder.train_sub()

    print("[INFO] Pre-computing frozen INC (scalar) and SUB (64-d) features...")
    def pack(name, frame):
        inc = builder.incongruity_scores(frame["question"], frame["title"])
        # Section 3.2.2 fusion head uses the 64-d SUB representation; the
        # scalar S_SUB stays available for the classical baselines.
        sub = builder.subjectivity_vectors(frame["question"])
        packed = dict(tokenized[name])
        packed["inc_signal"] = inc
        packed["sub_signal"] = sub
        return packed

    train_inputs = pack("train", train_df)
    val_inputs = pack("val", val_df)
    test_inputs = pack("test", test_df)

    y_train = train_df["label"].values.astype(np.float32)
    y_val = val_df["label"].values.astype(np.float32)
    y_test = test_df["label"].values.astype(np.float32)

    factory = DebertaHumorModelFactory(max_seq_length=args.max_seq_length)
    model = factory.build_classifier(use_title=True, use_inc=True, use_sub=True)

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
        f"[INFO] DeBERTa Run 3: [CLS] || f_INC || f_SUB, focal gamma={args.gamma}, "
        f"batch={args.batch_size}, float16, eta_max={args.lr}"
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

    model_save_path = os.path.join(args.output_dir, "DeBERTa_v3_Run3_Fused.keras")
    model.save(model_save_path)
    print(f"[SAVED] Fused Checkpoint: {model_save_path}")

    results_df = pd.DataFrame({
        "Model Name": ["DeBERTa-v3-Small Run 3 (Fusion MLP)"],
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
        "Fusion": ["[CLS](768) || INC(1) || SUB(64) -> Dense(256, relu) -> sigmoid"],
        "Epochs Trained": [len(history.epoch)],
        "Trainable Params": [model.count_params()],
    })
    results_df.to_csv(os.path.join(args.results_dir, "transformer_run3_results.csv"), index=False)
    from report_tables import append_deberta_run
    append_deberta_run(args.results_dir, run=3, accuracy_percent=acc * 100, f1=f1, dataset=dataset_name)
    try:
        results_df.to_excel(os.path.join(args.results_dir, "transformer_run3_results.xlsx"), index=False)
    except Exception:
        pass

    del model
    tf.keras.backend.clear_session()
    gc.collect()


if __name__ == "__main__":
    train_pipeline()
