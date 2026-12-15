#!/bin/bash
# =============================================================================
# rerun_all.sh — one-shot re-run of every experiment in the paper.
#
# Why this exists: the committed results/ folder was produced before the fixes
# in src/aux_features.py (trained INC/SUB) and src/pqa_data.py (de-duplicated
# splits), and its numbers do not match the reported tables. This driver rebuilds
# all of them into a fresh directory so the old artefacts are never overwritten.
#
# Usage
#   ./rerun_all.sh                      # submit a chained SLURM pipeline
#   ./rerun_all.sh --local              # run everything serially on this machine
#   ./rerun_all.sh --dry-run            # print what would run
#   ./rerun_all.sh --stages baseline,deberta
#   ./rerun_all.sh --seeds "42 43 44" --results-root results/rerun
#
# Stages (default: all, in this order)
#   baseline    CNN / LSTM, 100 and 1000 epochs          (20 + 20 model runs)
#   deberta     DeBERTa-v3-Small Run 1 / 2 / 3
#   comparison  4 backbones x Q, Q+Product x 3 seeds + biased-train cross-dataset
#   ablation    RoBERTa-large Control / +INC / +SUB / +INC+SUB
#   reports     regenerate comparison.md, ablation.md, baseline tables
#
# Environment
#   NEEDS_NETWORK=1 to allow the comparison / ablation data+model downloads.
#   SBATCH_ACCOUNT / SBATCH_PARTITION / SBATCH_TIME override the SLURM defaults.
# =============================================================================

set -euo pipefail

PROJECT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$PROJECT_DIR"

STAGES="baseline,deberta,comparison,ablation,reports"
RESULTS_ROOT="results/rerun"
COMPARISON_SPLITS="data/transformer_comparison/splits_70_15_15"
SEEDS="42 43 44"
MODE="slurm"          # slurm | local
DRY_RUN=0
NEEDS_NETWORK=${NEEDS_NETWORK:-0}
# Section 3.1 trains the full 100/1000-epoch static schedule with no early stop.
# Set VAL_EARLY_STOP=1 to instead restore the best validation checkpoint.
VAL_EARLY_STOP=${VAL_EARLY_STOP:-0}
FORCE=0

SBATCH_ACCOUNT=${SBATCH_ACCOUNT:-mscbdt2024}
SBATCH_PARTITION=${SBATCH_PARTITION:-normal}
SBATCH_TIME=${SBATCH_TIME:-24:00:00}
SBATCH_QOS=${SBATCH_QOS:-}

usage() {
    sed -n '2,27p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --local) MODE="local" ;;
        --dry-run) DRY_RUN=1 ;;
        --force) FORCE=1 ;;
        --stages) STAGES=$2; shift ;;
        --results-root) RESULTS_ROOT=$2; shift ;;
        --comparison-splits) COMPARISON_SPLITS=$2; shift ;;
        --seeds) SEEDS=$2; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
    shift
done

# ------------------------------------------------------------------ helpers
log() { printf '\n\033[1m[rerun_all] %s\033[0m\n' "$*"; }
warn() { printf '\033[33m[rerun_all][WARN] %s\033[0m\n' "$*" >&2; }
run() {
    # Echo and execute (or just echo under --dry-run).
    printf '  $ %s\n' "$*"
    if [[ $DRY_RUN -eq 0 ]]; then "$@"; fi
}

want_stage() {
    local needle=",$1,"
    [[ ",${STAGES}," == *"${needle}"* ]]
}

stage_dir() {
    local dir="$RESULTS_ROOT/$1"
    if [[ $DRY_RUN -eq 0 ]]; then mkdir -p "$dir"; fi
    printf '%s' "$dir"
}

require_clean_target() {
    local dir="$1"
    if [[ -e "$dir" ]] && [[ -n "$(ls -A "$dir" 2>/dev/null || true)" ]] && [[ $FORCE -eq 0 ]]; then
        echo "Refusing to reuse non-empty $dir; pass --force or choose a new --results-root" >&2
        exit 2
    fi
}

# Submit one GPU job. In local mode just run it inline.
#   submit_job <job-name> <command...>
submit_job() {
    local name=$1; shift
    if [[ "$MODE" == "local" ]]; then
        log "local: $name"
        run "$@"
        return
    fi
    local dep_args=()
    if [[ -n "${LAST_JOB:-}" ]]; then
        dep_args=(--dependency="afterok:${LAST_JOB}")
    fi
    local qos_args=()
    if [[ -n "$SBATCH_QOS" ]]; then qos_args=(--qos="$SBATCH_QOS"); fi
    if [[ $DRY_RUN -eq 1 ]]; then
        log "would submit: $name"
        printf '  $ sbatch %s --job-name=%s --time=%s %s\n' \
            "${dep_args[*]-}" "$name" "$SBATCH_TIME" "$*"
        return
    fi
    log "submit: $name"
    local out
    out=$(sbatch --parsable \
        --job-name="$name" \
        --account="$SBATCH_ACCOUNT" \
        --partition="$SBATCH_PARTITION" \
        --time="$SBATCH_TIME" \
        --nodes=1 --ntasks=1 --cpus-per-task=8 --gpus=1 --mem=64G \
        --output="logs/rerun_%j_${name}.out" \
        --error="logs/rerun_%j_${name}.err" \
        ${dep_args[@]+"${dep_args[@]}"} ${qos_args[@]+"${qos_args[@]}"} "$@")
    LAST_JOB=${out%%;*}
    log "-> job ${LAST_JOB} (${name})"
}

# Submit a Python command with the GPU environment already configured.
# Used for the comparison/ablation trainers, which are plain python entry points.
# sbatch treats its argument as a batch script and requires a shebang, so a
# `bash -lc "..."` command is rejected ("This does not look like a batch script").
# Write a real script instead.
submit_python() {
    local name=$1; shift
    mkdir -p logs
    local script="logs/${name}.sbatch"
    cat > "$script" <<EOF
#!/bin/bash
set -euo pipefail
cd '$PROJECT_DIR'
module load Anaconda3 slurm 2>/dev/null || true
module load cuda 2>/dev/null || true
source "\$(conda info --base)/etc/profile.d/conda.sh"
conda activate humor
if [[ -z "\${CONDA_PREFIX:-}" || ! -x "\$CONDA_PREFIX/bin/python" ]]; then
    echo "[ERROR] humor environment is not active" >&2
    exit 1
fi
export PATH="\$CONDA_PREFIX/bin:\$PATH"
hash -r
echo "[INFO] Active Python: \$(command -v python) (\$(python -V 2>&1))"
SITE=\$(python -c 'import site; print(site.getsitepackages()[0])')
NVIDIA=\$(find \$SITE/nvidia/*/lib/ -maxdepth 0 -type d 2>/dev/null | paste -sd ':' -)
export LD_LIBRARY_PATH=\${NVIDIA:-}:\$CONDA_PREFIX/lib:\${LD_LIBRARY_PATH:-}
export PYTHONPATH='$PROJECT_DIR/src':\${PYTHONPATH:-}
export TOKENIZERS_PARALLELISM=false
# Fail fast if the allocation did not actually give us an H800.
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader || true
python '$PROJECT_DIR/src/check_gpu.py' --require-gpu --torch-only
$*
EOF
    chmod +x "$script"
    submit_job "$name" "$script"
}

# =============================================================================
# Sanity checks
# =============================================================================
log "project:  $PROJECT_DIR"
log "mode:     $MODE"
log "stages:   $STAGES"
log "results:  $RESULTS_ROOT"
log "seeds:    $SEEDS"

for csv in data/Humorous.csv data/Non-humorous-unbiased.csv; do
    [[ -f "$csv" ]] || { echo "Missing $csv — run: python src/download_data.py" >&2; exit 2; }
done
if [[ ! -f data/Non-humorous-biased.csv && ! -f data/Non-humours-biased.csv ]]; then
    echo "Missing biased CSV — run: python src/download_data.py" >&2; exit 2
fi
if [[ $DRY_RUN -eq 0 ]]; then mkdir -p logs results; fi

# Baseline and DeBERTa Run 3 train the SUB extractor before any model run.
# That extractor reads data/ablation_auxiliary/sub_data, so it must be prepared
# on the login node (it downloads Amazon 2023 files) before the GPU jobs start.
# GPU nodes often have no outbound network, so a missing cache fails the job
# inside train_sub() rather than downloading there. Prepare it here whenever
# the login node can reach the source, even if NEEDS_NETWORK was left unset.
if [[ ! -f data/ablation_auxiliary/sub_data/train.csv \
   || ! -f data/ablation_auxiliary/sub_data/validation.csv ]]; then
    if ! python - <<'PY'
import urllib.request
url = "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/meta_categories/meta_All_Beauty.jsonl.gz"
try:
    urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=15).close()
except Exception:
    raise SystemExit(1)
PY
    then
        if want_stage baseline || want_stage deberta; then
            echo "Missing data/ablation_auxiliary/sub_data and the login node cannot reach Amazon 2023." >&2
            echo "Prepare it where the network works: NEEDS_NETWORK=1 ./rerun_all.sh --stages baseline" >&2
            exit 2
        fi
        warn "SUB data is not prepared; baseline and deberta-run3 will fail until it is"
    else
    log "preparing SUB data before baseline (login node has network)"
    run python - <<'PY'
from pathlib import Path
import pandas as pd
from evaluate_transformer_ablation import prepare_sub, text_key, AUX_PROFILE

root = Path("data/ablation_auxiliary")
excluded = set()
for name in ("Humorous.csv", "Non-humorous-biased.csv", "Non-humorous-unbiased.csv"):
    frame = pd.read_csv(Path("data") / name, dtype=str, keep_default_na=False)
    for column in ("question", "product_description"):
        if column in frame:
            excluded.update(text_key(value) for value in frame[column])
excluded.discard("")
prepare_sub(root, {"profile": AUX_PROFILE, "seed": 42, "source": "pqa_csv"}, excluded)
print("SUB data ready:", root / "sub_data")
PY
    fi
fi

# =============================================================================
# Stage 1 — classical baselines (100 / 1000 epochs)
# =============================================================================
if want_stage baseline; then
    for epochs in 100 1000; do
        out=$(stage_dir "baseline_${epochs}ep")
        require_clean_target "$out"
        extra=()
        if [[ "$VAL_EARLY_STOP" == "1" ]]; then extra=(--val_early_stopping); fi
        submit_job "rerun_baseline_${epochs}" \
            ./train_sbatch.sh baseline \
                --epochs "$epochs" \
                ${extra[@]+"${extra[@]}"} \
                --seed 42 \
                --output_dir "saved_models/rerun/baseline_${epochs}ep" \
                --results_dir "$out"
    done
fi

# =============================================================================
# Stage 2 — DeBERTa-v3-Small Run 1 / 2 / 3
# =============================================================================
if want_stage deberta; then
    out=$(stage_dir "deberta")
    require_clean_target "$out"
    # All three runs share one results dir so results/deberta_runs.csv accumulates
    # and report_tables.deberta_summary can build the classical-vs-DeBERTa table.
    submit_job "rerun_deberta_run1" \
        ./train_sbatch.sh deberta-run1 \
            --seed 42 \
            --output_dir "saved_models/rerun/deberta_run1" \
            --results_dir "$out"
    submit_job "rerun_deberta_run2" \
        ./train_sbatch.sh deberta-run2 \
            --seed 42 \
            --output_dir "saved_models/rerun/deberta_run2" \
            --results_dir "$out"
    submit_job "rerun_deberta_run3" \
        ./train_sbatch.sh deberta-run3 \
            --seed 42 \
            --output_dir "saved_models/rerun/deberta_run3" \
            --results_dir "$out"
fi

# =============================================================================
# Stage 3 — Transformer comparison (4 backbones x 2 inputs x N seeds + cross-dataset)
# =============================================================================
if want_stage comparison; then
    out=$(stage_dir "comparison")
    require_clean_target "$out"

    if [[ -f "$COMPARISON_SPLITS/preparation.json" ]]; then
        log "reusing prepared 70/15/15 split: $COMPARISON_SPLITS"
        PREP_CMD="true"
    else
        if [[ $NEEDS_NETWORK -ne 1 ]]; then
            warn "$COMPARISON_SPLITS not prepared; set NEEDS_NETWORK=1 to download data + pinned checkpoints"
            PREP_CMD="false"
        else
            PREP_CMD="true"
        fi
    fi

    # Preparation needs network, so it runs on the login node before submitting.
    if [[ "$PREP_CMD" == "true" && ! -f "$COMPARISON_SPLITS/preparation.json" ]]; then
        log "preparing comparison splits + pretrained checkpoints (network)"
        run python src/train_transformer_comparison.py \
            --prepare-only \
            --data-dir "$COMPARISON_SPLITS" \
            --seeds $SEEDS
    elif [[ "$PREP_CMD" == "false" ]]; then
        warn "skipping comparison: run --prepare-only with network first"
    fi

    if [[ "$PREP_CMD" == "true" ]]; then
        submit_python "rerun_comparison_train" \
            python src/train_transformer_comparison.py \
                --train-only \
                --device cuda \
                --data-dir "$COMPARISON_SPLITS" \
                --output "$out" \
                --seeds $SEEDS
        submit_python "rerun_comparison_report" \
            python src/evaluate_transformer_results.py \
                --runs-root "$out" \
                --force
    fi
fi

# =============================================================================
# Stage 4 — RoBERTa-large INC/SUB ablation (needs the comparison manifest)
# =============================================================================
if want_stage ablation; then
    out=$(stage_dir "ablation")
    require_clean_target "$out"
    if [[ ! -f "$RESULTS_ROOT/comparison/comparison.json" && -z "${LAST_JOB:-}" ]]; then
        warn "ablation needs $RESULTS_ROOT/comparison/comparison.json; run the comparison stage first"
    else
        if [[ $NEEDS_NETWORK -eq 1 && -f "$RESULTS_ROOT/comparison/comparison.json" ]]; then
            log "preparing auxiliary INC/SUB data (network; downloads Amazon 2023 samples)"
            run python src/evaluate_transformer_ablation.py \
                --prepare-only \
                --comparison-root "$RESULTS_ROOT/comparison" \
                --aux-dir data/ablation_auxiliary_rerun
        fi
        # comparison.json does not exist yet when jobs are only queued. Submit
        # anyway: afterok makes this start only after comparison training finishes.
        submit_python "rerun_ablation_train" \
            python src/evaluate_transformer_ablation.py --prepare-only \
                --comparison-root "$RESULTS_ROOT/comparison" \
                --aux-dir data/ablation_auxiliary_rerun "&&" \
            python src/evaluate_transformer_ablation.py --train \
                --comparison-root "$RESULTS_ROOT/comparison" \
                --aux-dir data/ablation_auxiliary_rerun \
                --output "$out" \
                --device cuda
    fi
fi

# =============================================================================
# Stage 5 — reports (baseline tables + comparison/ablation markdown)
# =============================================================================
if want_stage reports; then
    if [[ "$MODE" == "slurm" && -n "${LAST_JOB:-}" ]]; then
        log "reports wait until job ${LAST_JOB} finishes (afterok)"
        if [[ $DRY_RUN -eq 0 ]]; then
            sbatch --parsable --dependency="afterok:${LAST_JOB}" \
                --job-name="rerun_reports" \
                --account="$SBATCH_ACCOUNT" --partition="$SBATCH_PARTITION" \
                --time=00:30:00 --cpus-per-task=2 --gpus=1 --mem=16G \
                --output="logs/rerun_%j_reports.out" --error="logs/rerun_%j_reports.err" \
                --wrap="cd '$PROJECT_DIR' && ./rerun_all.sh --local --stages reports --results-root '$RESULTS_ROOT'" >/dev/null
        fi
    elif [[ $DRY_RUN -eq 1 ]]; then
        log "would merge baseline_100ep + baseline_1000ep into $RESULTS_ROOT/baseline_tables"
    else
        # train_and_evaluate.py only ever sees one epoch budget per process, so the
        # 100- and 1000-epoch runs are merged here into the paper's two wide tables.
        log "merging baseline runs into combined tables"
        PYTHONPATH="$PROJECT_DIR/src" python - "$RESULTS_ROOT" <<'PY'
import sys
from pathlib import Path

import pandas as pd

root = Path(sys.argv[1])
frames = []
for epochs in (100, 1000):
    run_dir = root / f"baseline_{epochs}ep"
    candidates = sorted(run_dir.glob("*live.xlsx"))
    if not candidates:
        print(f"[skip] no live workbook in {run_dir}")
        continue
    sheet = pd.read_excel(candidates[-1], sheet_name="All_Completed_Runs")
    frames.append(sheet)
    print(f"[merge] {run_dir} -> {len(sheet)} rows (epochs={epochs})")

if not frames:
    print("[skip] nothing to merge")
    sys.exit(0)

combined = pd.concat(frames, ignore_index=True).drop_duplicates(
    subset=["Dataset", "Epochs", "Model Architecture"], keep="last"
)
out = root / "baseline_tables"
out.mkdir(parents=True, exist_ok=True)
combined.to_csv(out / "all_baseline_runs.csv", index=False)
sys.path.insert(0, str(Path("src").resolve()))
from report_tables import write_baseline_tables  # noqa: E402

write_baseline_tables(combined.to_dict("records"), out)
print(f"[done] wrote {out}/table1_baseline_f1.csv and table2_baseline_accuracy.csv")
PY
    fi

    if [[ -f "$RESULTS_ROOT/comparison/comparison.json" ]]; then
        run python src/evaluate_transformer_results.py --runs-root "$RESULTS_ROOT/comparison" --force
    fi
    if [[ -f "$RESULTS_ROOT/ablation/ablation.json" ]]; then
        run python src/evaluate_transformer_ablation.py --output "$RESULTS_ROOT/ablation" --force
    fi
fi

# =============================================================================
# Summary
# =============================================================================
cat <<EOF

============================================================================
rerun_all.sh finished (mode=$MODE, dry_run=$DRY_RUN)

Artefacts
  baselines   $RESULTS_ROOT/baseline_100ep, $RESULTS_ROOT/baseline_1000ep
              merged tables -> $RESULTS_ROOT/baseline_tables
  deberta     $RESULTS_ROOT/deberta  (transformer_run{1,2,3}_results.*, deberta_runs.csv)
  comparison  $RESULTS_ROOT/comparison/comparison.md
  ablation    $RESULTS_ROOT/ablation/ablation.md
  models      saved_models/rerun/...
  aux cache   saved_models/aux (INC/SUB), data/ablation_auxiliary_rerun

Monitor (SLURM):  squeue -u "\$USER"
Logs:              logs/rerun_<JOBID>_<stage>.out / .err

Reminder: the committed results/ directory is untouched. Compare the new tables
against the paper before replacing anything there.
============================================================================
EOF
