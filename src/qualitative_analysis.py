import os
import argparse
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.model_selection import train_test_split

from gpu_utils import GPUUnavailableError, configure_tensorflow

# Inference-only: GPU is used when present. The previous unconditional
# `tf.config.set_visible_devices([], 'GPU')` forced CPU everywhere, including
# on the H800, and also made the analysis slower than the training run.

# ==============================================================================
# QUALITATIVE ERROR ANALYZER CLASS (OOP)
# ==============================================================================
class QualitativeAnalyzer:
    """Performs qualitative error analysis on trained humor detection models."""

    def __init__(self, dataset_name="Unbiased_PQA", model_filename="Humor_CNN_INC_SUB_Q_T.keras",
                 allow_cpu=False):
        self.project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.data_dir = os.path.join(self.project_dir, "data")
        self.models_dir = os.path.join(self.project_dir, "saved_models")
        self.results_dir = os.path.join(self.project_dir, "results")
        
        self.dataset_name = dataset_name
        self.model_filename = model_filename
        self.max_vocab_size = 10000
        self.max_seq_length = 50
        self.random_state = 42
        self.allow_cpu = allow_cpu

        os.makedirs(self.results_dir, exist_ok=True)

    def load_data_and_split(self):
        """Loads and prepares the exact 15% test split used in training.

        Uses the same de-duplicated loader as the training scripts, so the test
        rows here are the ones the model was actually scored on.
        """
        from pqa_data import load_pqa

        dataset = "unbiased" if "Unbiased" in self.dataset_name else "biased"
        target_df = load_pqa(self.data_dir, dataset)

        # Recreate exact 70/15/15 test split
        train_val_df, test_df = train_test_split(target_df, test_size=0.15, random_state=self.random_state, stratify=target_df['label'])
        train_df, _ = train_test_split(train_val_df, test_size=0.1765, random_state=self.random_state, stratify=train_val_df['label'])

        return train_df, test_df

    def prepare_test_inputs(self, train_df, test_df, model):
        """Tokenizes sequences and formats model inputs based on model requirements."""
        tokenizer = Tokenizer(num_words=self.max_vocab_size, oov_token="<unk>")
        tokenizer.fit_on_texts(train_df['question'].tolist() + train_df['title'].tolist())

        X_q_test = pad_sequences(tokenizer.texts_to_sequences(test_df['question']), maxlen=self.max_seq_length, padding='post')
        X_t_test = pad_sequences(tokenizer.texts_to_sequences(test_df['title']), maxlen=self.max_seq_length, padding='post')

        # Rebuild the trained INC/SUB signals exactly as training did. Feeding
        # zeros here (the old behaviour) analysed a model with its auxiliary
        # inputs blanked out, so the reported errors were not the model's own.
        from aux_features import AuxFeatureBuilder

        class _Cfg:
            pass
        cfg = _Cfg()
        cfg.data_dir = self.data_dir
        cfg.saved_models_dir = self.models_dir
        cfg.max_seq_length = self.max_seq_length
        cfg.max_vocab_size = self.max_vocab_size
        cfg.embedding_dim = 300
        builder = AuxFeatureBuilder(cfg, tokenizer.word_index, seed=self.random_state)

        # Match the model's own input widths: SUB is scalar for the classical
        # baseline and 64-d for the Transformer fusion head.
        widths = {tensor.name.split(":")[0]: tuple(tensor.shape[1:]) for tensor in model.inputs}
        num_inputs = len(model.inputs)
        if num_inputs == 1:
            return X_q_test

        inc_sig = builder.incongruity_scores(test_df['question'], test_df['title'])
        sub_width = widths.get("input_subjectivity_score") or widths.get("sub_signal")
        if sub_width is None:
            sub_sig = None
        elif sub_width[0] == 1:
            sub_sig = builder.subjectivity_scores(test_df['question'])
        else:
            sub_sig = builder.subjectivity_vectors(test_df['question'])

        if num_inputs == 2:
            return [X_q_test, X_t_test]
        if num_inputs == 3:
            return [X_q_test, X_t_test, inc_sig]
        if num_inputs == 4:
            return [X_q_test, X_t_test, inc_sig, sub_sig]
        return X_q_test

    def analyze(self, top_k=10):
        try:
            configure_tensorflow(allow_cpu=self.allow_cpu, mixed_precision="float32")
        except GPUUnavailableError as error:
            raise SystemExit(f"[gpu] {error}")

        # 1. Load Model
        model_path = os.path.join(self.models_dir, self.model_filename)
        if not os.path.exists(model_path):
            available = [f for f in os.listdir(self.models_dir) if f.endswith(".keras")]
            if available:
                print(f"[!] '{self.model_filename}' not found. Defaulting to available model: '{available[0]}'")
                model_path = os.path.join(self.models_dir, available[0])
                self.model_filename = available[0]
            else:
                raise FileNotFoundError(f"No trained .keras models found in {self.models_dir}")

        print(f"Loading trained model: {self.model_filename}...")
        model = tf.keras.models.load_model(model_path, compile=False)

        # 2. Prepare Data
        train_df, test_df = self.load_data_and_split()
        test_inputs = self.prepare_test_inputs(train_df, test_df, model)

        # 3. Predict Probabilities
        print(f"Running inference on {len(test_df)} test records...")
        probabilities = model.predict(test_inputs, verbose=0).flatten()

        results_df = test_df.copy().reset_index(drop=True)
        results_df['humor_probability'] = np.round(probabilities, 4)
        results_df['predicted_label'] = (probabilities >= 0.5).astype(int)

        # 4. Extract Key Error Groups
        # True Positives: Ground Truth = 1, Predicted = 1 (Highest probability first)
        true_positives = results_df[
            (results_df['label'] == 1) & (results_df['predicted_label'] == 1)
        ].sort_values(by='humor_probability', ascending=False)

        # False Negatives (Missed Humor): Ground Truth = 1, Predicted = 0 (Lowest probability first)
        false_negatives = results_df[
            (results_df['label'] == 1) & (results_df['predicted_label'] == 0)
        ].sort_values(by='humor_probability', ascending=True)

        # False Positives: Ground Truth = 0, Predicted = 1 (Highest probability first)
        false_positives = results_df[
            (results_df['label'] == 0) & (results_df['predicted_label'] == 1)
        ].sort_values(by='humor_probability', ascending=False)

        # 5. Display Formatted Previews in Console
        self._print_records("TRUE POSITIVES (Highly Confident Humor)", true_positives.head(top_k))
        self._print_records("FALSE NEGATIVES (Missed Humor - 'Should be funny, but model said NO')", false_negatives.head(top_k))
        self._print_records("FALSE POSITIVES (Serious Questions Falsely Flagged as Funny)", false_positives.head(top_k))

        # 6. Save to Excel
        output_excel = os.path.join(self.results_dir, f"qualitative_records_{self.model_filename.replace('.keras', '')}.xlsx")
        with pd.ExcelWriter(output_excel, engine='openpyxl') as writer:
            true_positives.to_excel(writer, sheet_name="True_Positives", index=False)
            false_negatives.to_excel(writer, sheet_name="False_Negatives_Missed", index=False)
            false_positives.to_excel(writer, sheet_name="False_Positives", index=False)
            results_df.to_excel(writer, sheet_name="All_Test_Predictions", index=False)

        print(f"\n [SUCCESS] Full qualitative analysis saved to:\n  --> {output_excel}\n")

    def _print_records(self, title, df_subset):
        print("\n" + "=" * 80)
        print(f" {title}")
        print("=" * 80)
        if df_subset.empty:
            print("No records found for this category.")
            return

        for idx, row in df_subset.iterrows():
            prob = row['humor_probability']
            q = row['question']
            t = row['title']
            print(f"• Prob: {prob*100:5.1f}% | Product : {t[:50]}")
            print(f"               | Question: \"{q}\"")
            print("-" * 80)


# ==============================================================================
# SCRIPT ENTRYPOINT
# ==============================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Qualitative Error Analysis for Humor Detection")
    parser.add_argument("--dataset", type=str, default="Unbiased_PQA", choices=["Unbiased_PQA", "Biased_PQA"])
    parser.add_argument("--model", type=str, default="Humor_CNN_INC_SUB_Q_T.keras", help="Model file in saved_models/")
    parser.add_argument("--top_k", type=int, default=5, help="Number of records to display in console")
    parser.add_argument("--allow_cpu", action="store_true", help="Permit CPU inference")
    args = parser.parse_args()

    analyzer = QualitativeAnalyzer(dataset_name=args.dataset, model_filename=args.model,
                                   allow_cpu=args.allow_cpu)
    analyzer.analyze(top_k=args.top_k)
