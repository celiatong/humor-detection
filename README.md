# Humor detection (PQA)

HKUST SuperPOD, NVIDIA H800. Run from the repo root after `conda activate humor`.

## 1. Setup (login node, once)

```bash
module load Anaconda3 slurm
source "$(conda info --base)/etc/profile.d/conda.sh"
conda env create -f environment.yml
conda activate humor
python -m pip install -r requirements.txt
mkdir -p logs results
```

## 2. Download data (login node, needs network to download)

```bash
python src/download_data.py
```

## 3. Reproduce every experiment

Login node, needs network for the comparison checkpoints and the ablation data:

###  Rerun all experiments
```bash
NEEDS_NETWORK=1 ./rerun_all.sh
```

That submits, in order, each with one H800:

| stage | what | output |
|---|---|---|
| baseline | CNN / LSTM, 100 and 1000 epochs | `results/rerun/baseline_100ep`, `baseline_1000ep` |
| deberta | DeBERTa-v3-Small Run 1, 2, 3 | `results/rerun/deberta` |
| comparison | 4 backbones × Q / Q+Product × seeds 42 43 44 | `results/rerun/comparison/comparison.md` |
| ablation | RoBERTa-large Control / +INC / +SUB / +INC+SUB | `results/rerun/ablation/ablation.md` |
| reports | merge the two baseline epoch budgets | `results/rerun/baseline_tables` |

`reports` is submitted with `--dependency=afterok` on the last training job, so it runs only after training finishes.

Watch it:

```bash
squeue -u "$USER"
tail -f logs/rerun_<JOBID>_rerun_baseline_100.out
```

## 4. Run one stage

```bash
./rerun_all.sh --stages baseline
./rerun_all.sh --stages deberta
NEEDS_NETWORK=1 ./rerun_all.sh --stages comparison
NEEDS_NETWORK=1 ./rerun_all.sh --stages ablation
./rerun_all.sh --local --stages reports
```

`ablation` needs `results/rerun/comparison/comparison.json` from a finished comparison stage.

## 5. Single jobs

```bash
sbatch train_sbatch.sh baseline --epochs 100
sbatch train_sbatch.sh baseline --epochs 1000
sbatch train_sbatch.sh deberta-run1
sbatch train_sbatch.sh deberta-run2
sbatch train_sbatch.sh deberta-run3
```

Comparison and ablation (prepare on the login node, train on a GPU node):

```bash
python src/train_transformer_comparison.py --prepare-only \
    --data-dir data/transformer_comparison/splits_70_15_15
sbatch train_sbatch.sh compare --train

python src/evaluate_transformer_ablation.py --prepare-only
sbatch train_sbatch.sh ablation --train
```

Reprint finished tables:

```bash
bash train_sbatch.sh compare
bash train_sbatch.sh ablation
```
