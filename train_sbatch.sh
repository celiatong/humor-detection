#!/bin/bash

#SBATCH --job-name=deberta_humor
#SBATCH --account=mscbdt2024
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus=1
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=logs/job_%j.out
#SBATCH --error=logs/job_%j.err

usage() {
    cat <<'EOF'
Usage:
  train_sbatch.sh [baseline] [--epochs 100|1000] [baseline options]
  train_sbatch.sh deberta-run1 [options]
  train_sbatch.sh deberta-run2 [options]
  train_sbatch.sh deberta-run3 [options]
  train_sbatch.sh compare --train [training options]
  train_sbatch.sh compare [--runs-root DIR] [--report-out FILE] [--force]
  train_sbatch.sh ablation --train [training options]
  train_sbatch.sh ablation [--output DIR] [--force]
  train_sbatch.sh compare --final-test DIR --test-csv FILE --selection-out FILE [--matched-results DIR]
  train_sbatch.sh ablation --selection FILE --cross-dataset DIR --test-csv FILE
  train_sbatch.sh compare-and-ablate --final-test DIR --test-csv FILE --selection-out FILE --cross-dataset DIR [--matched-results DIR]
  train_sbatch.sh baseline-then-compare [compare options]
  train_sbatch.sh baseline-then-compare-and-ablate [compare-and-ablate options]

baseline            Replicates the Ziser et al. CNN / LSTM dual-encoders
                    (src/train_and_evaluate.py). Pass --epochs 100 or 1000.
deberta-run1        DeBERTa-v3-Small cross-encoder, BCE, batch 32, AdamW 1e-5.
deberta-run2        Same encoder + focal loss, batch 128 float16, warmup+cosine.
deberta-run3        Run 2 plus the frozen INC/SUB fusion MLP head.
compare --train     Runs the prepared eight-configuration Transformer comparison.
ablation --train    Trains INC/SUB and the four RoBERTa-large seed-42 configurations.
Without --train, compare and ablation report existing results (Python 3.10+).
The --final-test and explicit archive arguments replay historical results.
Historical combined modes require Python 3.12.
Set REPORT_PYTHON to select the Python executable for these modes.
Set SBATCH_TIME to override the default wall-clock limit (default 04:00:00).
EOF
}


mode=${1:-baseline}
if (( $# > 0 )); then
    shift
fi

run_report() (
        set -euo pipefail
        mode=$1
        shift
        cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
        report_python=${REPORT_PYTHON:-python}
        if [[ "$mode" == compare || "$mode" == ablation ]]; then
            "$report_python" -c 'import sys; sys.exit("Report requires Python 3.10 or later.") if sys.version_info < (3, 10) else None'
        else
            "$report_python" -c 'import sys; sys.exit("Report evaluation requires Python 3.12 or later.") if sys.version_info < (3, 12) else None'
        fi
        case "$mode" in
            compare)
                if [[ "${1:-}" == --train ]]; then
                    shift
                    exec "$report_python" src/train_transformer_comparison.py --train-only --device cuda "$@"
                fi
                exec "$report_python" src/evaluate_transformer_results.py "$@"
                ;;
            ablation) exec "$report_python" src/evaluate_transformer_ablation.py "$@" ;;
        esac

        comparison_args=()
        cross_dataset=
        selection_out=
        test_csv=
        while (( $# )); do
            case "$1" in
                --final-test|--test-csv|--selection-out|--cross-dataset|--matched-results)
                    if (( $# < 2 )) || [[ -z "$2" || "$2" == --* ]]; then
                        echo "Missing value for $1" >&2
                        exit 2
                    fi
                    case "$1" in
                        --cross-dataset) cross_dataset=$2 ;;
                        --selection-out) selection_out=$2 ;;
                        --test-csv) test_csv=$2 ;;
                    esac
                    if [[ "$1" != --cross-dataset ]]; then
                        comparison_args+=("$1" "$2")
                    fi
                    shift 2
                    ;;
                *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
            esac
        done
        if [[ -z "$cross_dataset" || -z "$test_csv" || -z "$selection_out" ]]; then
            echo "compare-and-ablate requires --cross-dataset, --test-csv and --selection-out" >&2
            exit 2
        fi
        "$report_python" src/evaluate_transformer_results.py "${comparison_args[@]}"
        exec "$report_python" src/evaluate_transformer_ablation.py \
            --selection "$selection_out" --cross-dataset "$cross_dataset" --test-csv "$test_csv"
)

case "$mode" in
    -h|--help) usage; exit 0 ;;
    compare|ablation|compare-and-ablate) run_report "$mode" "$@"; exit $? ;;
    baseline-then-compare|baseline-then-compare-and-ablate)
        if (( $# == 0 )); then
            usage >&2
            exit 2
        fi
        ;;
    baseline|deberta-run1|deberta-run2|deberta-run3) ;;
    *) usage >&2; exit 2 ;;
esac

echo "=========================================================="
echo "Job Execution ID:    $SLURM_JOB_ID"
echo "Allocated Node:      $(hostname)"
echo "Submission Dir:      $SLURM_SUBMIT_DIR"
echo "Start Time:          $(date)"
echo "=========================================================="

# Display GPU Allocation State
nvidia-smi

# Load system CUDA if available (as fallback)
module load cuda 2>/dev/null || module load cuda/12.2 2>/dev/null || true

# Activate Conda Environment
CONDA_BASE=$(conda info --base 2>/dev/null || echo "$HOME/miniconda3")
if [ -f "$CONDA_BASE/etc/profile.d/conda.sh" ]; then
    source "$CONDA_BASE/etc/profile.d/conda.sh"
else
    eval "$(conda shell.bash hook 2>/dev/null)"
fi

conda activate humor

# `conda activate` does not always move this env ahead of the shared Anaconda
# on PATH, so `python` can remain /cm/shared/apps/Anaconda3/.../python (3.11).
if [[ -z "${CONDA_PREFIX:-}" || ! -x "$CONDA_PREFIX/bin/python" ]]; then
    echo "[ERROR] humor environment is not active" >&2
    exit 1
fi
export PATH="$CONDA_PREFIX/bin:$PATH"
hash -r
echo "[INFO] Active Python: $(command -v python) ($(python -V 2>&1))"

# ==============================================================================
# 🚀 FIX: Dynamic path discovery of Conda-installed CUDA/cuDNN libraries
# ==============================================================================
echo "[INFO] Configuring LD_LIBRARY_PATH to avoid dlopen warnings..."

# 1. Fetch site-packages location for the active environment
SITE_PACKAGES=$(python -c "import site; print(site.getsitepackages()[0])")

# 2. Gather library endpoints for deep-learning runtime binaries (cuDNN, cuBLAS, cuFFT, etc.)
NVIDIA_LIBS=$(find $SITE_PACKAGES/nvidia/*/lib/ -maxdepth 0 -type d 2>/dev/null | paste -sd ":" -)

# 3. Export to LD_LIBRARY_PATH dynamically
if [ ! -z "$NVIDIA_LIBS" ]; then
    export LD_LIBRARY_PATH=$NVIDIA_LIBS:$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
    echo "[INFO] Dynamic library resolution successful."
else
    export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
    echo "[WARN] Custom libraries missing. Reverted to standard Conda prefix."
fi

# Ensure Python includes local src folder
export PYTHONPATH="${PYTHONPATH}:./src"

# ==============================================================================

# Verify TensorFlow GPU Detection state
# ---------------------------------------------------------------------------
# GPU pre-flight
# ---------------------------------------------------------------------------
# The old check only printed list_physical_devices(), which reports a GPU even
# when the script later hides it (that is exactly how job 881431 ran on CPU).
# check_gpu.py actually executes a matmul and verifies where it ran, and exits
# non-zero when no H800 is usable, so a CPU fallback fails in seconds.
echo "[INFO] Running GPU pre-flight check (H800)..."
echo "[INFO] Active Python: $(which python)"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader || true
python src/check_gpu.py --require-gpu || {
    echo "[ERROR] No usable GPU. Refusing to run on CPU." >&2
    echo "[ERROR] Check that the job got --gpus=1 and that CUDA libs resolve." >&2
    exit 1
}

# Prepare Directories
mkdir -p data saved_models results logs

# Dispatch the requested recipe. The previous script always ran
# train_transformer.py (DeBERTa Run 1) even in `baseline` mode, so the
# classical baseline job actually produced Transformer numbers.
case "$mode" in
    baseline)
        # Section 3.1: CNN / LSTM dual-encoders, static LR, batch 32, 100 or 1000 epochs.
        python src/train_and_evaluate.py "$@" || exit $?
        ;;
    deberta-run1)
        # Text-only cross-encoder. Train both splits named in the report.
        for split in unbiased biased; do
            python src/train_transformer.py --data_dir ./data --output_dir ./saved_models \
                --results_dir ./results --batch_size 32 --lr 1e-5 --epochs 10 --patience 3 \
                --max_seq_length 128 --dataset "$split" "$@" || exit $?
        done
        ;;
    deberta-run2)
        # Text-only, focal gamma=2, batch 128 float16, warmup + cosine to 0.
        for split in unbiased biased; do
            python src/train_transformer_enhanced.py --data_dir ./data --output_dir ./saved_models \
                --results_dir ./results --batch_size 128 --lr 1e-5 --epochs 10 --patience 3 \
                --gamma 2.0 --max_seq_length 128 --dataset "$split" "$@" || exit $?
        done
        ;;
    deberta-run3)
        # Run 2 plus the frozen INC/SUB fusion MLP head.
        for split in unbiased biased; do
            python src/train_transformer_fused.py --data_dir ./data --output_dir ./saved_models \
                --results_dir ./results --batch_size 128 --lr 1e-5 --epochs 10 --patience 3 \
                --gamma 2.0 --max_seq_length 128 --dataset "$split" "$@" || exit $?
        done
        ;;
esac

if [[ "$mode" == baseline-then-* ]]; then
    run_report "${mode#baseline-then-}" "$@" || exit $?
fi

echo "=========================================================="
echo "Job Completed at: $(date)"
echo "=========================================================="
