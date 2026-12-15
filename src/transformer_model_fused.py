import os
import numpy as np
import tensorflow as tf
import keras_hub

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# ==============================================================================
# 1. DeBERTa-v3 Preprocessor
# ==============================================================================
class DebertaPreprocessor:
    """Handles tokenization and auxiliary signal packaging for DeBERTa-v3."""
    def __init__(self, model_preset="deberta_v3_small_en", max_seq_length=128):
        self.max_seq_length = max_seq_length
        self.preprocessor = keras_hub.models.DebertaV3Preprocessor.from_preset(
            model_preset, sequence_length=max_seq_length
        )

    def tokenize_pairs(self, questions, titles=None, inc_signals=None, sub_signals=None):
        """Tokenizes text pairs and safely packages numerical signal arrays."""
        q_tensor = tf.constant(questions, dtype=tf.string)
        if titles is not None:
            t_tensor = tf.constant(titles, dtype=tf.string)
            processed = self.preprocessor(x=(q_tensor, t_tensor))
        else:
            processed = self.preprocessor(x=q_tensor)

        features = processed[0] if isinstance(processed, tuple) else processed
        
        model_inputs = {
            "token_ids": np.array(features["token_ids"]),
            "padding_mask": np.array(features["padding_mask"])
        }

        # Include auxiliary signals formatted as (batch_size, 1)
        if inc_signals is not None:
            model_inputs["inc_signal"] = np.array(inc_signals, dtype=np.float32).reshape(-1, 1)
        if sub_signals is not None:
            sub_array = np.array(sub_signals, dtype=np.float32)
            if sub_array.ndim == 1:
                sub_array = sub_array.reshape(-1, 1)
            if sub_array.shape[-1] != 64:
                raise ValueError(
                    "Subjectivity must be the 64-d LSTM representation, "
                    f"got shape {sub_array.shape}"
                )
            model_inputs["sub_signal"] = sub_array

        return model_inputs

# ==============================================================================
# 2. DeBERTa-v3 Model Factory
# ==============================================================================
class DebertaHumorModelFactory:
    """Builds a Unified Feature-Fused DeBERTa-v3 classifier."""
    def __init__(self, model_preset="deberta_v3_small_en", max_seq_length=128):
        self.model_preset = model_preset
        self.max_seq_length = max_seq_length

    def build_classifier(self, use_title=True, use_inc=False, use_sub=False, dropout_rate=0.3):
        input_ids = tf.keras.Input(shape=(self.max_seq_length,), dtype=tf.int32, name="token_ids")
        padding_mask = tf.keras.Input(shape=(self.max_seq_length,), dtype=tf.int32, name="padding_mask")
        
        inputs = {"token_ids": input_ids, "padding_mask": padding_mask}

        deberta_backbone = keras_hub.models.DebertaV3Backbone.from_preset(self.model_preset)
        backbone_outputs = deberta_backbone(inputs)

        if isinstance(backbone_outputs, dict):
            sequence_output = backbone_outputs["sequence_output"]
        else:
            sequence_output = backbone_outputs

        # [CLS] representation (Index 0)
        cls_token_representation = tf.keras.layers.Lambda(
            lambda x: x[:, 0, :], name="cls_token_extraction"
        )(sequence_output)

        # h_fused = [h_[CLS] || f_INC || f_SUB]. Missing features are zero-masked
        # so the two-layer MLP width stays identical across ablations.
        if use_inc:
            inc_input = tf.keras.Input(shape=(1,), dtype=tf.float32, name="inc_signal")
            inputs["inc_signal"] = inc_input
        else:
            inc_input = tf.keras.layers.Lambda(
                lambda x: tf.zeros((tf.shape(x)[0], 1), dtype=tf.float32),
                name="inc_zero_mask",
            )(cls_token_representation)

        if use_sub:
            sub_input = tf.keras.Input(shape=(64,), dtype=tf.float32, name="sub_signal")
            inputs["sub_signal"] = sub_input
        else:
            sub_input = tf.keras.layers.Lambda(
                lambda x: tf.zeros((tf.shape(x)[0], 64), dtype=tf.float32),
                name="sub_zero_mask",
            )(cls_token_representation)

        combined_features = tf.keras.layers.Concatenate(name="feature_fusion")(
            [cls_token_representation, inc_input, sub_input]
        )

        # y = sigmoid(W2 · ReLU(W1 · h_fused + b1) + b2)
        hidden = tf.keras.layers.Dense(256, activation="relu", name="fusion_mlp_hidden")(combined_features)
        hidden = tf.keras.layers.Dropout(dropout_rate, name="classifier_dropout")(hidden)
        output_probability = tf.keras.layers.Dense(
            1, activation="sigmoid", dtype="float32", name="classification_output"
        )(hidden)

        return tf.keras.models.Model(inputs=inputs, outputs=output_probability, name="Feature_Fused_DeBERTa")
