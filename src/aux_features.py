"""Shared, *trained* INC / SUB linguistic feature extractors (Keras 3).

Section 2.2 of the methodology requires two **pre-trained** auxiliary signals.
Previously ``train_and_evaluate.py`` and ``train_transformer_fused.py`` built the
extractors and called ``predict`` immediately, so every "engineered feature" was
a random projection and every reported INC/SUB gain was noise. This module makes
the extractors actually trainable, cached, and frozen before use.

INC (Incongruity)
    A shared Bi-LSTM encodes the question and the product title. The scalar score
    is the paper's Section 2.2 value

        S_INC = exp(-|| V_q - V_t ||_1)

    i.e. the exponentiated negative Manhattan distance (bounded in (0, 1], no
    overflow when one vector is longer than the other, which the
    ``exp(-(||Vq|| - ||Vt||))`` variant suffered from). Training pairs are the
    real (question, title) pairs labelled 1 plus randomly mismatched title pairs
    labelled 0, trained with binary cross-entropy.

SUB (Subjectivity)
    A Bi-LSTM + sigmoid classifier separating objective product descriptions (0)
    from subjective user reviews (1). Its scalar output in [0, 1] is the
    subjectivity score described in Section 2.2.

Both extractors are persisted under ``saved_models/aux`` together with the
vocabulary fingerprint and the training configuration, so reruns reuse the exact
same frozen features instead of silently re-randomising them.
"""

import hashlib
import json
import os

import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import (
    Bidirectional,
    Dense,
    Embedding,
    Input,
    LSTM,
    Lambda,
)
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.sequence import pad_sequences

AUX_PROFILE = {
    "inc_max_pairs": 6000,
    "inc_negatives_per_positive": 1,
    "inc_epochs": 6,
    "sub_max_per_class": 8000,
    "sub_epochs": 4,
    "batch_size": 128,
    "hidden_dim": 64,
}


def _fingerprint(payload):
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


class AuxFeatureBuilder:
    """Trains / caches the frozen INC and SUB extractors for one tokenizer."""

    def __init__(self, config, word_index, seed=42, allow_untrained=False):
        self.config = config
        self.word_index = dict(word_index)
        self.seed = seed
        self.allow_untrained = allow_untrained
        self.vocab = config.max_vocab_size
        self.length = config.max_seq_length
        self.embedding_dim = config.embedding_dim
        self.aux_dir = os.path.join(config.saved_models_dir, "aux")
        os.makedirs(self.aux_dir, exist_ok=True)
        tf.keras.utils.set_random_seed(seed)

    # ---------------------------------------------------------------- helpers
    def _path(self, name):
        return os.path.join(self.aux_dir, f"{name}.weights.h5")

    def _meta_path(self, name):
        return os.path.join(self.aux_dir, f"{name}.json")

    def _read_meta(self, name):
        path = self._meta_path(name)
        if not os.path.exists(path):
            return None
        with open(path, encoding="utf-8") as stream:
            return json.load(stream)

    def _write_meta(self, name, record):
        with open(self._meta_path(name), "w", encoding="utf-8") as stream:
            json.dump(record, stream, indent=2, sort_keys=True)
            stream.write("\n")

    def _vocab_hash(self):
        return _fingerprint(sorted(self.word_index.items()))

    def _encode(self, texts):
        from tensorflow.keras.preprocessing.text import Tokenizer

        tokenizer = Tokenizer(num_words=self.vocab, oov_token="<unk>")
        tokenizer.word_index = self.word_index
        return pad_sequences(
            tokenizer.texts_to_sequences(list(texts)),
            maxlen=self.length,
            padding="post",
        )

    # ---------------------------------------------------------- INC extractor
    def _build_inc(self):
        embedding = Embedding(self.vocab, self.embedding_dim, name="inc_embedding")
        shared = Bidirectional(LSTM(64), name="inc_bilstm")
        q_in = Input(shape=(self.length,), name="inc_q_in")
        t_in = Input(shape=(self.length,), name="inc_t_in")
        q_vec = shared(embedding(q_in))
        t_vec = shared(embedding(t_in))
        # S_INC = exp(-||V_q - V_t||_1), bounded in (0, 1].
        score = Lambda(
            lambda x: tf.exp(-tf.reduce_sum(tf.abs(x[0] - x[1]), axis=1, keepdims=True)),
            name="incongruity_score",
        )([q_vec, t_vec])
        return Model(inputs=[q_in, t_in], outputs=score, name="Incongruity_Extractor")

    def train_inc(self, questions, titles):
        """Fit (or load) the Siamese INC extractor on real vs mismatched pairs."""
        signature = {
            "task": "siamese_manhattan_incongruity",
            "vocab_sha256": self._vocab_hash(),
            "max_vocab_size": self.vocab,
            "max_seq_length": self.length,
            "embedding_dim": self.embedding_dim,
            "seed": self.seed,
            "profile": AUX_PROFILE,
        }
        record = self._read_meta("inc")
        if record is not None and record.get("signature") == signature and os.path.exists(self._path("inc")):
            print("  [aux] Reusing frozen INC extractor:", self._path("inc"))
            return self._load_inc()
        if not self.allow_untrained:
            print("  [aux] Training INC extractor (real vs mismatched pairs)...")

        q_seqs = self._encode(questions)
        t_seqs = self._encode(titles)
        rng = np.random.default_rng(self.seed)
        limit = min(len(q_seqs), AUX_PROFILE["inc_max_pairs"])
        q_pos, t_pos = q_seqs[:limit], t_seqs[:limit]
        q_neg, t_neg = [], []
        for index in range(limit):
            for _ in range(AUX_PROFILE["inc_negatives_per_positive"]):
                pick = int(rng.integers(0, len(t_seqs)))
                guard = 0
                while t_seqs[pick].tolist() == t_seqs[index].tolist() and guard < 10:
                    pick = int(rng.integers(0, len(t_seqs)))
                    guard += 1
                q_neg.append(q_seqs[index])
                t_neg.append(t_seqs[pick])
        x_q = np.concatenate([q_pos, np.asarray(q_neg)], axis=0)
        x_t = np.concatenate([t_pos, np.asarray(t_neg)], axis=0)
        y = np.concatenate([np.ones(len(q_pos)), np.zeros(len(q_neg))]).astype(np.float32)

        order = rng.permutation(len(y))
        x_q, x_t, y = x_q[order], x_t[order], y[order]
        split = int(len(y) * 0.9)

        model = self._build_inc()
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
            loss=tf.keras.losses.BinaryCrossentropy(),
            metrics=["accuracy"],
        )
        model.fit(
            [x_q[:split], x_t[:split]], y[:split],
            validation_data=([x_q[split:], x_t[split:]], y[split:]),
            epochs=AUX_PROFILE["inc_epochs"],
            batch_size=AUX_PROFILE["batch_size"],
            verbose=2,
        )
        model.save_weights(self._path("inc"))
        self._write_meta("inc", {"signature": signature})
        return model

    def _load_inc(self):
        model = self._build_inc()
        model.load_weights(self._path("inc"))
        model.trainable = False
        return model

    # ---------------------------------------------------------- SUB extractor
    def _sub_dataset(self):
        """Find SUB CSVs from either a first run or a rerun.

        First run:  data/ablation_auxiliary/sub_data/{train,validation}.csv
        Rerun:      data/ablation_auxiliary_rerun/sub_data/{train,validation}.csv
        """
        roots = [
            os.path.join(self.config.data_dir, "ablation_auxiliary", "sub_data"),
            os.path.join(self.config.data_dir, "ablation_auxiliary_rerun", "sub_data"),
            os.path.join(os.path.dirname(self.config.data_dir), "ablation_auxiliary", "sub_data"),
            os.path.join(os.path.dirname(self.config.data_dir), "ablation_auxiliary_rerun", "sub_data"),
        ]
        import pandas as pd

        for root in roots:
            paths = [os.path.join(root, f"{split}.csv") for split in ("train", "validation")]
            if all(os.path.exists(path) for path in paths):
                print(f"  [aux] Using SUB data: {root}")
                return {
                    split: pd.read_csv(path, dtype=str, keep_default_na=False)
                    for split, path in zip(("train", "validation"), paths)
                }
        return None

    def _build_sub(self):
        embedding = Embedding(self.vocab, self.embedding_dim, name="sub_embedding")
        q_in = Input(shape=(self.length,), name="sub_q_in")
        hidden = Bidirectional(LSTM(64), name="sub_bilstm")(embedding(q_in))
        # 64-d representation used by the Transformer fusion head (Section 3.2.2).
        representation = Dense(64, activation="tanh", name="subjectivity_representation")(hidden)
        # Section 2.2: one subjectivity score in [0, 1] for the classical baselines.
        score = Dense(1, activation="sigmoid", name="subjectivity_score")(representation)
        return Model(inputs=q_in, outputs=score, name="Subjectivity_Extractor")

    def _build_sub_dual(self):
        """Same trained weights, exposing both the scalar score and the 64-d vector."""
        embedding = Embedding(self.vocab, self.embedding_dim, name="sub_embedding")
        q_in = Input(shape=(self.length,), name="sub_q_in")
        hidden = Bidirectional(LSTM(64), name="sub_bilstm")(embedding(q_in))
        representation = Dense(64, activation="tanh", name="subjectivity_representation")(hidden)
        score = Dense(1, activation="sigmoid", name="subjectivity_score")(representation)
        return Model(inputs=q_in, outputs=[score, representation], name="Subjectivity_Extractor")


    def train_sub(self):
        """Fit (or load) the subjectivity classifier on descriptions vs reviews."""
        frames = self._sub_dataset()
        if frames is None:
            message = (
                "Subjectivity extractor needs data/ablation_auxiliary/sub_data/{train,validation}.csv "
                "(product_description = objective, review = subjective). Run "
                "`python src/evaluate_transformer_ablation.py --prepare-only` first."
            )
            if not self.allow_untrained:
                raise FileNotFoundError(message)
            print("  [aux][WARN] " + message)
            print("  [aux][WARN] SUB will be a randomly initialised encoder; results marked untrained.")
            return self._build_sub()

        signature = {
            "task": "description_vs_review_subjectivity",
            "vocab_sha256": self._vocab_hash(),
            "max_vocab_size": self.vocab,
            "max_seq_length": self.length,
            "embedding_dim": self.embedding_dim,
            "seed": self.seed,
            "profile": AUX_PROFILE,
        }
        record = self._read_meta("sub")
        if record is not None and record.get("signature") == signature and os.path.exists(self._path("sub")):
            print("  [aux] Reusing frozen SUB extractor:", self._path("sub"))
            return self._load_sub()
        print("  [aux] Training SUB extractor (objective description vs subjective review)...")

        def pack(frame):
            frame = frame.copy()
            frame["label"] = frame["label"].astype(int)
            parts = [frame[frame["label"] == label] for label in (0, 1)]
            parts = [part.head(AUX_PROFILE["sub_max_per_class"]) for part in parts]
            import pandas as pd

            frame = pd.concat(parts, ignore_index=True).sample(frac=1.0, random_state=self.seed)
            return self._encode(frame["text"].tolist()), frame["label"].values.astype(np.float32)

        x_train, y_train = pack(frames["train"])
        x_val, y_val = pack(frames["validation"])

        model = self._build_sub()
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
            loss=tf.keras.losses.BinaryCrossentropy(),
            metrics=["accuracy"],
        )
        model.fit(
            x_train, y_train,
            validation_data=(x_val, y_val),
            epochs=AUX_PROFILE["sub_epochs"],
            batch_size=AUX_PROFILE["batch_size"],
            verbose=2,
        )
        model.save_weights(self._path("sub"))
        self._write_meta("sub", {"signature": signature})
        return model

    def _load_sub(self):
        model = self._build_sub_dual()
        model.load_weights(self._path("sub"))
        model.trainable = False
        return model

    # -------------------------------------------------------------- inference
    def incongruity_scores(self, questions, titles):
        model = self._load_inc()
        scores = model.predict([self._encode(questions), self._encode(titles)], verbose=0)
        del model
        tf.keras.backend.clear_session()
        return np.asarray(scores, dtype=np.float32).reshape(-1, 1)

    def subjectivity_scores(self, texts):
        """Scalar subjectivity in [0, 1] (Section 2.2)."""
        model = self._load_sub()
        scores, _ = model.predict(self._encode(texts), verbose=0)
        del model
        tf.keras.backend.clear_session()
        return np.asarray(scores, dtype=np.float32).reshape(-1, 1)

    def subjectivity_vectors(self, texts):
        """64-d subjectivity representation for the Transformer fusion head."""
        model = self._load_sub()
        _, vectors = model.predict(self._encode(texts), verbose=0)
        del model
        tf.keras.backend.clear_session()
        return np.asarray(vectors, dtype=np.float32)
