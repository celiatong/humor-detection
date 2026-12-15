import os
import gc
import argparse
from datetime import datetime
import numpy as np
import pandas as pd
# Set TF_GPU_ALLOCATOR / OMP_NUM_THREADS *before* TensorFlow is imported:
# TF reads these at runtime init, so setting them inside main() would be too late.
import gpu_utils

gpu_utils.configure_runtime_environment()

import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input, Embedding, LSTM, Dense, Concatenate,
    Conv1D, GlobalMaxPooling1D, Dropout, Bidirectional
)
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.model_selection import train_test_split

# Reused by the Transformer fusion run so both routes share identical features.
from aux_features import AuxFeatureBuilder
from gpu_utils import GPUUnavailableError, configure_tensorflow

# ==============================================================================
# 1. HARDWARE & ENVIRONMENT SETUP
# ==============================================================================
# GPU configuration happens in main() via gpu_utils.configure_tensorflow(), which
# raises unless a GPU is actually visible (or --allow_cpu is passed). The old
# inline block only printed a warning and then trained 40 models on the CPU.

# ==============================================================================
# 2. CONFIGURATION CLASS
# ==============================================================================
class ExperimentConfig:
    """Central configuration for hyperparameters and paths.

    Section 3.1: CNN and LSTM dual encoders, five input variants, vanilla
    Adam or SGD, a static learning rate, no weight decay, and batch size 32.
    Epoch budgets are the reported 100-epoch and 1000-epoch schedules.
    """
    def __init__(self, epochs=100, batch_size=32, optimizer="adam", learning_rate=1e-3,
                 use_val_early_stopping=False, patience=3,
                 data_dir=None, saved_models_dir=None, results_dir=None):
        self.project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.data_dir = data_dir or os.path.join(self.project_dir, "data")
        self.saved_models_dir = saved_models_dir or os.path.join(self.project_dir, "saved_models")
        self.results_dir = results_dir or os.path.join(self.project_dir, "results")
        
        self.max_vocab_size = 10000
        self.max_seq_length = 50
        self.embedding_dim = 300
        self.batch_size = batch_size
        self.epochs = epochs
        self.optimizer_name = optimizer
        self.learning_rate = learning_rate
        self.use_val_early_stopping = use_val_early_stopping
        self.patience = patience
        self.random_state = 42

        # Section 3.1 lists exactly five input variants. The earlier "" alias was
        # byte-identical to "Q" (same tower, same inputs) yet was reported as a
        # separate "CNN"/"LSTM" row, which is why those rows disagreed with their
        # own "CNN_Q"/"LSTM_Q" counterparts. The alias is gone; "Q" is the
        # question-only model.
        self.encoders = ["CNN", "LSTM"]
        self.feature_variants = ["Q", "Q+T", "INC_Q+T", "SUB_Q+T", "INC_SUB_Q+T"]
        
        os.makedirs(self.saved_models_dir, exist_ok=True)
        os.makedirs(self.results_dir, exist_ok=True)

        # Permanent live checkpoint path
        self.excel_path = os.path.join(
            self.results_dir,
            f"humor_ablation_results_{self.epochs}epochs_live.xlsx",
        )
        self.completed = self._load_completed()

    def _load_completed(self):
        if not os.path.exists(self.excel_path):
            return set()
        try:
            done = pd.read_excel(self.excel_path, sheet_name="All_Completed_Runs")
        except Exception:
            return set()
        return set(zip(done["Dataset"], done["Model Architecture"]))

# ==============================================================================
# 3. DATASET MANAGER CLASS
# ==============================================================================
class DatasetManager:
    """Loads and formats the Biased and Unbiased datasets."""
    def __init__(self, config: ExperimentConfig):
        self.config = config

    def prepare_datasets(self):
        from pqa_data import load_pqa

        # The report uses every released row (9,571 + 9,571 = 19,142).
        biased_dataset = load_pqa(
            self.config.data_dir, "biased", dedup=False, drop_missing_title=False
        )
        unbiased_dataset = load_pqa(
            self.config.data_dir, "unbiased", dedup=False, drop_missing_title=False
        )

        for name, frame in (("Biased_PQA", biased_dataset), ("Unbiased_PQA", unbiased_dataset)):
            ratio = frame["label"].value_counts(normalize=True).to_dict()
            if min(ratio.values()) < 0.45:
                raise ValueError(f"{name} is not close to balanced after cleaning: {ratio}")
            print(f" Loaded {name}: {len(frame)} samples")

        return {
            "Biased_PQA": biased_dataset,
            "Unbiased_PQA": unbiased_dataset
        }

# ==============================================================================
# 4. TEXT PREPROCESSOR & FEATURE EXTRACTOR
# ==============================================================================
class TextPreprocessor:
    """Handles tokenization and sequence padding."""
    def __init__(self, config: ExperimentConfig):
        self.config = config
        self.tokenizer = Tokenizer(num_words=config.max_vocab_size, oov_token="<unk>")

    def fit_and_transform(self, train_df, val_df, test_df):
        all_text = train_df['question'].tolist() + train_df['title'].tolist()
        self.tokenizer.fit_on_texts(all_text)

        def encode_seqs(df):
            q_seq = pad_sequences(
                self.tokenizer.texts_to_sequences(df['question']),
                maxlen=self.config.max_seq_length,
                padding='post'
            )
            t_seq = pad_sequences(
                self.tokenizer.texts_to_sequences(df['title']),
                maxlen=self.config.max_seq_length,
                padding='post'
            )
            y = df['label'].values
            return q_seq, t_seq, y

        X_q_train, X_t_train, y_train = encode_seqs(train_df)
        X_q_val, X_t_val, y_val = encode_seqs(val_df)
        X_q_test, X_t_test, y_test = encode_seqs(test_df)

        return (X_q_train, X_t_train, y_train), (X_q_val, X_t_val, y_val), (X_q_test, X_t_test, y_test)

# ==============================================================================
# 5. MODEL FACTORY CLASS (Keras 3 Scope Safe)
# ==============================================================================
class ModelFactory:
    """Builds functional Keras 3 neural network architectures."""
    def __init__(self, config: ExperimentConfig):
        self.config = config

    def _optimizer(self):
        # Section 3.1: vanilla Adam or SGD, static learning rate, no weight decay.
        name = self.config.optimizer_name.lower()
        lr = self.config.learning_rate
        if name == "adam":
            return tf.keras.optimizers.Adam(learning_rate=lr)
        if name == "sgd":
            return tf.keras.optimizers.SGD(learning_rate=lr)
        raise ValueError(f"Section 3.1 allows only adam or sgd, got {self.config.optimizer_name!r}")


    def build_classifier(self, encoder_type: str, variant: str):
        suffix = variant.replace("+", "_") if variant else "plain"
        safe_name = f"Humor_{encoder_type}_{suffix}"
        embedding = Embedding(self.config.max_vocab_size, self.config.embedding_dim)

        def encode(x_input, prefix):
            emb = embedding(x_input)
            if encoder_type == "CNN":
                conv = Conv1D(128, kernel_size=5, activation='relu', name=f"{prefix}_conv1d")(emb)
                return GlobalMaxPooling1D(name=f"{prefix}_gpool")(conv)
            else:
                # Summary table: Bi-LSTM. 64 units per direction.
                return Bidirectional(LSTM(64), name=f"{prefix}_bilstm")(emb)

        inputs = []
        features = []

        # Question input
        q_in = Input(shape=(self.config.max_seq_length,), name="input_question")
        inputs.append(q_in)
        features.append(encode(q_in, "q"))

        # Product Title input
        if "T" in variant:
            t_in = Input(shape=(self.config.max_seq_length,), name="input_title")
            inputs.append(t_in)
            features.append(encode(t_in, "t"))

        # Incongruity input
        if "INC" in variant:
            inc_in = Input(shape=(1,), name="input_incongruity_score")
            inputs.append(inc_in)
            features.append(inc_in)

        # Subjectivity input
        if "SUB" in variant:
            sub_in = Input(shape=(1,), name="input_subjectivity_score")
            inputs.append(sub_in)
            features.append(sub_in)

        merged = Concatenate(name="feature_concat")(features) if len(features) > 1 else features[0]
        dense = Dense(128, activation='relu', name="dense_hidden")(merged)
        dropout = Dropout(0.3, name="dense_dropout")(dense)
        output = Dense(1, activation='sigmoid', name="classification_output")(dropout)

        model = Model(inputs=inputs, outputs=output, name=safe_name)
        model.compile(
            optimizer=self._optimizer(),
            loss='binary_crossentropy',
            metrics=[
                'accuracy',
                tf.keras.metrics.Precision(name='precision'),
                tf.keras.metrics.Recall(name='recall')
            ]
        )
        return model

# ==============================================================================
# 6. MODEL TRAINER CLASS
# ==============================================================================
class ModelTrainer:
    """Executes model training, evaluation, and saves artifacts immediately."""
    def __init__(self, config: ExperimentConfig):
        self.config = config

    def train_and_eval(self, model: Model, train_inputs, y_train, val_inputs, y_val, test_inputs, y_test, model_display_name):
        # Section 3.1 studies the full static-LR schedule (100 or 1000 epochs).
        # The learning rate is never decayed. Early stopping is off by default so
        # the reported schedule stays faithful, but --val_early_stopping can be
        # enabled to make the classical baselines use the validation split the
        # same way the Transformer runs do (they restore the best val checkpoint).
        callbacks = []
        if self.config.use_val_early_stopping:
            callbacks.append(
                tf.keras.callbacks.EarlyStopping(
                    monitor="val_loss",
                    patience=self.config.patience,
                    restore_best_weights=True,
                    verbose=1,
                )
            )
        print(f"  --> [1/2 Training] {model_display_name} for {self.config.epochs} epochs...")
        history = model.fit(
            train_inputs, y_train,
            validation_data=(val_inputs, y_val),
            epochs=self.config.epochs,
            batch_size=self.config.batch_size,
            callbacks=callbacks,
            verbose=0
        )

        # Validation macro-F1 of the final epoch, reported alongside the test
        # score so the two model families can be compared on the same footing.
        val_precision = float(history.history["val_precision"][-1])
        val_recall = float(history.history["val_recall"][-1])
        val_f1 = (2 * val_precision * val_recall) / (val_precision + val_recall + 1e-8)
        val_acc = float(history.history["val_accuracy"][-1])

        print(f"  --> [2/2 Evaluating] Evaluating {model_display_name} immediately on Test Set...")
        eval_results = model.evaluate(test_inputs, y_test, verbose=0)
        
        loss = float(eval_results[0])
        acc = float(eval_results[1])
        precision = float(eval_results[2])
        recall = float(eval_results[3])
        f1 = (2 * precision * recall) / (precision + recall + 1e-8)

        # Save model weights to disk
        save_path = os.path.join(self.config.saved_models_dir, f"{model.name}.keras")
        model.save(save_path)

        # Flush Keras computation graph memory
        del model
        tf.keras.backend.clear_session()
        gc.collect()

        return {
            "Test Accuracy (%)": round(acc * 100, 2),
            "F1-Score": round(float(f1), 4),
            "Precision": round(float(precision), 4),
            "Recall": round(float(recall), 4),
            "Test Loss": round(float(loss), 4),
            "Val Accuracy (%)": round(val_acc * 100, 2),
            "Val F1-Score": round(val_f1, 4),
            "Epochs Trained": len(history.epoch),
        }


# ==============================================================================
# 7. ABLATION STUDY PIPELINE (WITH LIVE INCREMENTAL EXCEL SAVE)
# ==============================================================================
class AblationStudyPipeline:
    """Orchestrates runs and writes results to Excel immediately after each model."""
    def __init__(self, config: ExperimentConfig):
        self.config = config
        self.dataset_manager = DatasetManager(config)
        self.preprocessor = TextPreprocessor(config)
        self.factory = ModelFactory(config)
        self.trainer = ModelTrainer(config)
        self.all_results = []
        self.completed = set(getattr(config, "completed", set()))

    def _prepare_inputs(self, variant, q, t, inc, sub):
        if variant == "Q":
            return q
        elif variant == "Q+T":
            return [q, t]
        elif variant == "INC_Q+T":
            return [q, t, inc]
        elif variant == "SUB_Q+T":
            return [q, t, sub]
        elif variant == "INC_SUB_Q+T":
            return [q, t, inc, sub]
        raise ValueError(f"Unknown variant: {variant}")

    def _save_incremental_excel(self):
        """Writes current completed results to disk after every single model run."""
        if not self.all_results:
            return

        df_all = pd.DataFrame(self.all_results)
        
        with pd.ExcelWriter(self.config.excel_path, engine='openpyxl') as writer:
            # 1. Raw Detailed Results sheet
            df_all.to_excel(writer, sheet_name="All_Completed_Runs", index=False)

            # 2. Side-by-Side Comparison Pivot (if data is present)
            if "Dataset" in df_all.columns and "Model Architecture" in df_all.columns:
                try:
                    pivot_df = df_all.pivot(
                        index="Model Architecture", 
                        columns="Dataset", 
                        values="Test Accuracy (%)"
                    ).reset_index()

                    if "Biased_PQA" in pivot_df.columns and "Unbiased_PQA" in pivot_df.columns:
                        pivot_df["Accuracy Delta (Biased - Unbiased)"] = (
                            pivot_df["Biased_PQA"] - pivot_df["Unbiased_PQA"]
                        ).round(2)

                    pivot_df.to_excel(writer, sheet_name="Comparison_Summary", index=False)
                except Exception:
                    pass

            # 3. Metadata sheet
            metadata_df = pd.DataFrame({
                "Parameter": [
                    "Epochs", "Batch Size", "Optimizer", "Learning Rate",
                    "Weight Decay", "Schedule", "Loss", "Max Vocab Size",
                    "Seq Length", "Embedding Dim", "Last Update",
                ],
                "Value": [
                    self.config.epochs, self.config.batch_size, self.config.optimizer_name,
                    self.config.learning_rate, 0.0, "static", "binary_crossentropy",
                    self.config.max_vocab_size, self.config.max_seq_length,
                    self.config.embedding_dim, datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                ]
            })
            metadata_df.to_excel(writer, sheet_name="Metadata", index=False)

    def run(self):
        datasets = self.dataset_manager.prepare_datasets()

        for dataset_name, df in datasets.items():
            print(f"\n=======================================================")
            print(f" BENCHMARKING DATASET: {dataset_name}")
            print(f"=======================================================")

            # 70% Train, 15% Val, 15% Test
            train_val_df, test_df = train_test_split(df, test_size=0.15, random_state=self.config.random_state, stratify=df['label'])
            train_df, val_df = train_test_split(train_val_df, test_size=0.1765, random_state=self.config.random_state, stratify=train_val_df['label'])

            (X_q_tr, X_t_tr, y_tr), (X_q_val, X_t_val, y_val), (X_q_te, X_t_te, y_te) = \
                self.preprocessor.fit_and_transform(train_df, val_df, test_df)

            print(" Generating linguistic signals (Incongruity & Subjectivity)...")
            # These are real, trained, frozen encoders (see aux_features.py). The
            # previous code predicted from freshly-initialised random networks,
            # so every INC/SUB feature and reported gain was noise.
            builder = AuxFeatureBuilder(
                self.config,
                self.preprocessor.tokenizer.word_index,
                seed=self.config.random_state,
            )
            builder.train_inc(train_df["question"].tolist(), train_df["title"].tolist())
            inc_tr = builder.incongruity_scores(train_df["question"], train_df["title"])
            inc_val = builder.incongruity_scores(val_df["question"], val_df["title"])
            inc_te = builder.incongruity_scores(test_df["question"], test_df["title"])

            builder.train_sub()
            sub_tr = builder.subjectivity_scores(train_df["question"])
            sub_val = builder.subjectivity_scores(val_df["question"])
            sub_te = builder.subjectivity_scores(test_df["question"])

            for encoder in self.config.encoders:
                for variant in self.config.feature_variants:
                    model_display_name = f"{encoder}_{variant}"
                    if (dataset_name, model_display_name) in self.completed:
                        print(f"  [RESUME] Skipping completed {dataset_name} | {model_display_name}")
                        continue
                    
                    tr_in = self._prepare_inputs(variant, X_q_tr, X_t_tr, inc_tr, sub_tr)
                    val_in = self._prepare_inputs(variant, X_q_val, X_t_val, inc_val, sub_val)
                    te_in = self._prepare_inputs(variant, X_q_te, X_t_te, inc_te, sub_te)

                    model = self.factory.build_classifier(encoder, variant)
                    
                    # 1. Train and Evaluate immediately
                    metrics = self.trainer.train_and_eval(
                        model, tr_in, y_tr, val_in, y_val, te_in, y_te, model_display_name
                    )

                    # 2. Append metrics
                    record = {
                        "Dataset": dataset_name,
                        "Epochs": self.config.epochs,
                        "Model Architecture": model_display_name,
                        "Encoder": encoder,
                        "Feature Config": variant,
                        **metrics
                    }
                    self.all_results.append(record)

                    # 3. Save to Excel right away!
                    self._save_incremental_excel()
                    print(f"  [SAVED TO EXCEL] {dataset_name} | {model_display_name}: "
                          f"Acc={metrics['Test Accuracy (%)']}%, F1={metrics['F1-Score']}")

        from report_tables import write_baseline_tables

        table_dir = write_baseline_tables(self.all_results, self.config.results_dir)
        print(f"\nAll experiments complete! Live file fully updated at:\n  --> {self.config.excel_path}")
        print(f"Report tables written under:\n  --> {table_dir}\n")

# ==============================================================================
# 8. ENTRYPOINT
# ==============================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Humor Detection Ablation Study")
    parser.add_argument(
        "--epochs", type=int, default=100, choices=(100, 1000),
        help="Section 3.1 schedules: 100 (standard) or 1000 (asymptotic capacity).",
    )
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size (methodology: 32)")
    parser.add_argument(
        "--optimizer", type=str, default="adam", choices=("adam", "sgd"),
        help="Vanilla optimizer with a static learning rate and no weight decay.",
    )
    parser.add_argument("--lr", type=float, default=1e-3, help="Static learning rate")
    parser.add_argument(
        "--val_early_stopping", action="store_true",
        help="Restore the best validation-loss checkpoint (matches the Transformer protocol).",
    )
    parser.add_argument("--patience", type=int, default=3, help="Early-stopping patience")
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Seed for Python, NumPy, TensorFlow, and the train/val/test split.",
    )
    parser.add_argument("--resume", action="store_true",
                        help="Skip dataset/model pairs already saved in the live Excel.")
    parser.add_argument("--data_dir", type=str, default=None, help="Directory holding the PQA CSVs")
    parser.add_argument("--output_dir", type=str, default=None, help="Directory for saved .keras models")
    parser.add_argument("--results_dir", type=str, default=None, help="Directory for the live Excel/tables")
    parser.add_argument(
        "--allow_cpu", action="store_true",
        help="Permit CPU execution. Off by default so an H800 run cannot silently become a CPU run.",
    )
    parser.add_argument(
        "--mixed_precision", choices=("float32", "mixed_float16"), default="float32",
        help="Section 3.1 baselines are float32. mixed_float16 is optional and not the reported protocol.",
    )
    args = parser.parse_args()
    if args.batch_size != 32:
        parser.error("Section 3.1 baselines use batch size 32")
    if args.lr <= 0:
        parser.error("learning rate must be positive")

    # Reproducibility: the earlier script never seeded Python/NumPy/TF, so no
    # baseline run could be reproduced. Seed before any model or split is made.
    import random
    random.seed(args.seed)
    np.random.seed(args.seed)
    tf.keras.utils.set_random_seed(args.seed)

    try:
        configure_tensorflow(
            allow_cpu=args.allow_cpu, mixed_precision=args.mixed_precision
        )
    except GPUUnavailableError as error:
        parser.exit(1, f"[gpu] {error}\n")

    print(
        f"Starting pipeline with {args.epochs} epochs, "
        f"{args.optimizer} lr={args.lr}, batch={args.batch_size}, seed={args.seed}, static schedule..."
    )
    config = ExperimentConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        optimizer=args.optimizer,
        learning_rate=args.lr,
        use_val_early_stopping=args.val_early_stopping,
        patience=args.patience,
        data_dir=args.data_dir,
        saved_models_dir=args.output_dir,
        results_dir=args.results_dir,
    )
    config.random_state = args.seed
    if not args.resume:
        config.completed = set()
    else:
        print(f"[RESUME] {len(config.completed)} completed runs loaded from {config.excel_path}")
    pipeline = AblationStudyPipeline(config)
    pipeline.run()
