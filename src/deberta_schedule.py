"""Shared DeBERTa Run 2/3 schedule from Section 3.3.

AdamW (eta_max=1e-5, weight decay 0.01), linear warmup from 0 to eta_max,
then cosine decay toward zero. Binary focal loss uses gamma=2.0.
"""

import tensorflow as tf


class CosineWarmupFromZero(tf.keras.optimizers.schedules.LearningRateSchedule):
    """Linear warmup 0 -> peak_lr, then cosine decay of the peak down to 0.

    Must be a LearningRateSchedule, not a plain function. Under mixed precision
    Keras wraps AdamW in LossScaleOptimizer, which calls ``schedule()`` with no
    step argument; a plain function then raises
    ``schedule() missing 1 required positional argument: 'step'``.
    """

    def __init__(self, peak_lr, total_steps, warmup_ratio=0.1):
        self.peak_lr = float(peak_lr)
        self.total_steps = int(total_steps)
        self.warmup_steps = max(1, int(total_steps * warmup_ratio))
        self.decay_steps = max(1, self.total_steps - self.warmup_steps)
        self.cosine = tf.keras.optimizers.schedules.CosineDecay(
            initial_learning_rate=self.peak_lr,
            decay_steps=self.decay_steps,
            alpha=0.0,
        )

    def __call__(self, step=None):
        # LossScaleOptimizer reads the schedule with no step while checking for
        # non-finite gradients. The optimizer step counter is the real value.
        if step is None:
            return tf.cast(self.peak_lr, tf.float32)
        step = tf.cast(step, tf.float32)
        warm = self.peak_lr * (step / tf.cast(self.warmup_steps, tf.float32))
        cooled = self.cosine(step - tf.cast(self.warmup_steps, tf.float32))
        return tf.where(step < tf.cast(self.warmup_steps, tf.float32), warm, cooled)

    def get_config(self):
        return {
            "peak_lr": self.peak_lr,
            "total_steps": self.total_steps,
            "warmup_ratio": self.warmup_steps / max(1, self.total_steps),
        }


def cosine_warmup_from_zero(peak_lr, total_steps, warmup_ratio=0.1):
    return CosineWarmupFromZero(peak_lr, total_steps, warmup_ratio)
