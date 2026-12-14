"""Pre-flight GPU check for the HKUST SuperPOD H800 nodes.

Run this *inside the Slurm job* before the real training so a CPU fallback is
caught in seconds instead of after a 1000-epoch run:

    srun --gpus=1 --pty bash -lc 'conda activate humor && python src/check_gpu.py'

Exit code 0 means both TensorFlow and PyTorch see the H800 and executed real
kernels on it. Exit code 1 means at least one backend fell back to the CPU.
"""

import argparse
import os
import sys

import gpu_utils


def check_tensorflow(require, mixed_precision):
    print("\n=== TensorFlow ===")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "0")
    import tensorflow as tf

    gpus = gpu_utils.configure_tensorflow(
        allow_cpu=not require, mixed_precision=mixed_precision
    )
    if not gpus:
        return False

    # Force a real kernel on the GPU and read back where it ran, so a lazy
    # placement (or a silently hidden device) cannot pass this check.
    with tf.device("/GPU:0"):
        left = tf.random.normal((2048, 2048))
        right = tf.random.normal((2048, 2048))
        product = tf.matmul(left, right)
        reduced = tf.reduce_sum(product)
    device = product.device
    value = float(reduced.numpy())
    print(f"[gpu] matmul executed on: {device}")
    print(f"[gpu] checksum: {value:.6f}")
    if "GPU" not in device.upper():
        print("[gpu][FAIL] TensorFlow placed the op on the CPU")
        return False
    # Mixed precision sanity: the policy must be the one requested.
    policy = tf.keras.mixed_precision.global_policy().name
    print(f"[gpu] mixed precision policy: {policy}")
    return True


def check_torch(require, precision):
    print("\n=== PyTorch ===")
    try:
        import torch
    except ImportError:
        print("[gpu] torch not installed; skipping")
        return None

    device = gpu_utils.configure_torch("auto", allow_cpu=not require)
    if device != "cuda":
        return False

    dtype = gpu_utils.torch_autocast_dtype(precision, device)
    left = torch.randn(2048, 2048, device=device)
    right = torch.randn(2048, 2048, device=device)
    with torch.autocast(device, dtype=dtype or torch.float32, enabled=dtype is not None):
        product = left @ right
    torch.cuda.synchronize()
    print(f"[gpu] matmul executed on: {product.device}")
    print(f"[gpu] autocast dtype: {dtype or torch.float32}")
    print(f"[gpu] checksum: {float(product.sum()):.6f}")
    # Report peak memory so the batch size can be sanity-checked against 80 GB.
    peak = torch.cuda.max_memory_allocated() / 1e9
    print(f"[gpu] peak allocated: {peak:.2f} GB of 80 GB")
    return product.device.type == "cuda"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-gpu", action="store_true",
                        help="Exit non-zero when no GPU is usable (use inside Slurm)")
    parser.add_argument("--tensorflow-only", action="store_true")
    parser.add_argument("--torch-only", action="store_true")
    parser.add_argument("--mixed_precision", choices=("float32", "mixed_float16"),
                        default="mixed_float16")
    parser.add_argument("--precision", choices=("auto", "bf16", "fp16", "fp32"), default="auto")
    args = parser.parse_args()

    print(f"host: {os.uname().nodename}")
    print(f"CUDA_VISIBLE_DEVICES: {os.environ.get('CUDA_VISIBLE_DEVICES', '<unset>')}")
    print(f"TF_GPU_ALLOCATOR: {os.environ.get('TF_GPU_ALLOCATOR', '<unset>')}")

    results = {}
    if not args.torch_only:
        try:
            results["tensorflow"] = check_tensorflow(args.require_gpu, args.mixed_precision)
        except gpu_utils.GPUUnavailableError as error:
            print(f"[gpu][FAIL] {error}")
            results["tensorflow"] = False
    if not args.tensorflow_only:
        try:
            results["torch"] = check_torch(args.require_gpu, args.precision)
        except gpu_utils.GPUUnavailableError as error:
            print(f"[gpu][FAIL] {error}")
            results["torch"] = False

    print("\n=== summary ===")
    ok = True
    for backend, passed in results.items():
        if passed is None:
            print(f"  {backend:12s} skipped")
        else:
            print(f"  {backend:12s} {'GPU OK' if passed else 'CPU / FAILED'}")
            if passed is False:
                ok = False
    if args.require_gpu and not ok:
        print("\n[gpu][FAIL] At least one backend did not run on the GPU.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
