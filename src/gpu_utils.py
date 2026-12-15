"""Shared GPU configuration and hard assertions for both TF and PyTorch paths.

Why this module exists
----------------------
The committed ``src/train_transformer.py`` contained

    tf.config.set_visible_devices([], 'GPU')

which hides every GPU from TensorFlow. The SLURM job still received an H800, so
``nvidia-smi`` looked healthy and the pre-flight check even printed
``GPUs Detected: [GPU:0]`` — but TensorFlow then ran on the host CPU. The proof
is in ``logs/job_881431.err``:

    XLA service initialized for platform Host
    StreamExecutor [0]: Host, Default Version (Driver: 0.0.0 ...)

versus a job that really used the card (``logs/job_881694.err``):

    StreamExecutor [0]: NVIDIA H800, Compute Capability 9.0a (DNN: 9.10.2)

Silently falling back to CPU is the expensive failure mode: a 1000-epoch
baseline or a RoBERTa-large sweep takes orders of magnitude longer and the run
still "succeeds". Every entry point therefore calls :func:`require_gpu`, which
raises unless the caller explicitly opts into CPU with ``--allow_cpu``.
"""

import os

# ---------------------------------------------------------------------------
# Environment knobs that must be set before TF/torch initialise the runtime.
# ---------------------------------------------------------------------------

def configure_runtime_environment():
    """Set H800-friendly runtime flags. Safe to call more than once."""
    # H800 (Hopper, SM 9.0): the async allocator avoids the fragmentation stalls
    # that the default BFC allocator hits when 40+ models are built in one job.
    os.environ.setdefault("TF_GPU_ALLOCATOR", "cuda_malloc_async")
    # Keep oneDNN from silently running conv/LSTM kernels on the CPU.
    os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "1")
    # The Slurm job requests 8 CPUs; tell BLAS/OMP to use them.
    os.environ.setdefault("OMP_NUM_THREADS", str(min(8, os.cpu_count() or 1)))
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    # Tokenizers fork per DataLoader worker; silence the fork warning.
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


class GPUUnavailableError(RuntimeError):
    """Raised when a GPU is required but none is visible."""


# ---------------------------------------------------------------------------
# TensorFlow
# ---------------------------------------------------------------------------

def configure_tensorflow(allow_cpu=False, mixed_precision=None, memory_limit_mb=None):
    """Enable memory growth on every visible GPU and optionally set precision.

    Returns the list of visible GPU devices. Raises :class:`GPUUnavailableError`
    when ``allow_cpu`` is False and no GPU is visible, so a CPU fallback can
    never be mistaken for a GPU run.
    """
    configure_runtime_environment()
    import tensorflow as tf

    if mixed_precision:
        # Set before any layer is built. "mixed_float16" uses the H800 Tensor
        # Cores; the classifier head keeps a float32 output for BCE stability.
        tf.keras.mixed_precision.set_global_policy(mixed_precision)

    gpus = tf.config.list_physical_devices("GPU")
    if not gpus:
        if allow_cpu:
            print("[gpu][WARN] No GPU visible; running on CPU because --allow_cpu was given.")
            print("[gpu][WARN] Any accuracy from this run is NOT an H800 result.")
            return []
        raise GPUUnavailableError(
            "No GPU is visible to TensorFlow, so this run would silently use the CPU.\n"
            "  * On SuperPOD, submit through Slurm (train_sbatch.sh / rerun_all.sh) so --gpus=1 is granted.\n"
            "  * Check `nvidia-smi` and that the conda env has the CUDA build (nvidia-*-cu12 wheels).\n"
            "  * Do not add tf.config.set_visible_devices([], 'GPU') to any training script.\n"
            "  * Pass --allow_cpu only for a deliberate smoke test on a laptop."
        )

    for gpu in gpus:
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError as error:
            # Already initialised: growth must be set before the first GPU op.
            print(f"[gpu][WARN] Could not set memory growth on {gpu.name}: {error}")
        if memory_limit_mb:
            try:
                tf.config.set_logical_device_configuration(
                    gpu,
                    [tf.config.LogicalDeviceConfiguration(memory_limit=memory_limit_mb)],
                )
            except RuntimeError as error:
                print(f"[gpu][WARN] Could not cap {gpu.name} memory: {error}")

    describe_tensorflow(tf, gpus)
    return gpus


def describe_tensorflow(tf=None, gpus=None):
    """Print the concrete device TensorFlow will execute on."""
    if tf is None:
        import tensorflow as tf
    if gpus is None:
        gpus = tf.config.list_physical_devices("GPU")
    policy = tf.keras.mixed_precision.global_policy().name
    print(f"[gpu] TensorFlow {tf.__version__} | mixed precision policy: {policy}")
    for gpu in gpus:
        try:
            details = tf.config.experimental.get_device_details(gpu)
        except Exception:  # older builds
            details = {}
        name = details.get("device_name", gpu.name)
        memory = details.get("device_memory_limit", 0)
        print(f"[gpu]   {gpu.name}: {name}" + (f" ({memory / 1e9:.1f} GB)" if memory else ""))
    if not gpus:
        print("[gpu]   no GPU (CPU execution)")


# ---------------------------------------------------------------------------
# PyTorch
# ---------------------------------------------------------------------------

def configure_torch(device="auto", allow_cpu=False, allow_tf32=True):
    """Resolve and validate the torch device, then print what will be used."""
    configure_runtime_environment()
    import torch

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    if device == "cuda" and not torch.cuda.is_available():
        raise GPUUnavailableError(
            "CUDA was requested but torch.cuda.is_available() is False.\n"
            "  * Submit through Slurm (--gpus=1) rather than running on the login node.\n"
            "  * requirements.txt pins torch==2.8.0 from the cu128 index; verify with\n"
            "    `python -c 'import torch; print(torch.version.cuda)'`."
        )
    if device != "cuda" and not allow_cpu:
        raise GPUUnavailableError(
            f"Resolved device is '{device}', not CUDA. Refusing to train on CPU without --allow_cpu."
        )

    if device == "cuda":
        # TF32 keeps fp32 matmuls on the Tensor Cores (H800: ~3x fp32 throughput)
        # with fp32-range accumulation, so it is safe for a fp32 protocol run.
        torch.backends.cuda.matmul.allow_tf32 = allow_tf32
        torch.backends.cudnn.allow_tf32 = allow_tf32
        # cuDNN benchmark picks the fastest kernel per fixed input shape, which
        # every run here uses (--fixed-padding keeps sequence lengths constant).
        torch.backends.cudnn.benchmark = True
        properties = torch.cuda.get_device_properties(0)
        print(
            f"[gpu] torch {torch.__version__} (CUDA {torch.version.cuda}) | "
            f"{properties.name} | {properties.total_memory / 1e9:.1f} GB | "
            f"bf16={torch.cuda.is_bf16_supported()} | tf32={allow_tf32}"
        )
    else:
        print("[gpu][WARN] torch running on CPU (--allow_cpu given).")
    return device


def torch_autocast_dtype(precision, device):
    """Map a --precision choice onto an autocast dtype (or None for plain fp32)."""
    import torch

    if device != "cuda" or precision == "fp32":
        return None
    if precision == "bf16":
        return torch.bfloat16
    if precision == "fp16":
        return torch.float16
    # auto: bf16 on H800 (no loss scaling, fp32 exponent range)
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
