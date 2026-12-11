# HKUST Superpod Deep Learning: Humor Detection 🚀

This repository contains the fine-tuning pipeline for humor detection in Product Question Answering (PQA) datasets using **DeBERTa-v3** natively in Keras 3 / TensorFlow.

This setup is fully optimized for **NVIDIA H800 (80GB) GPUs** on the HKUST Superpod, implementing dynamic memory allocation, Tensor-Core-powered **Mixed Precision (float16)**, **Cosine Decay learning rate schedules**, and **Binary Focal Crossentropy Loss**.

---

## SuperPOD setup

```bash
module load Anaconda3 slurm
source "$(conda info --base)/etc/profile.d/conda.sh"

git clone https://github.com/celiatong/humor-detection.git
cd humor-detection

conda env create -f environment.yml

conda activate humor
python -m pip install -r requirements.txt
mkdir -p logs results
```

## Download the data

Download them before `sbatch` (needs network access):

```bash
python src/download_data.py
```

This writes, relative to the repo root:

| Local file | Source |
|---|---|
| `data/Humorous.csv` | AWS S3 `Humorous.csv` |
| `data/Non-humorous-unbiased.csv` | AWS S3 `Non-humorous-unbiased.csv` |
| `data/Non-humorous-biased.csv` | AWS S3 `Non-humours-biased.csv` (published key is misspelled; saved locally with the name the training scripts expect) |
| `data/README.txt` | AWS S3 `README.txt` |

Files that already exist are skipped. Pass `--force` to re-download, or `--dest DIR` to choose another folder.

## Run a job

```bash
sbatch train_sbatch.sh        # Original DeBERTa training
bash train_sbatch.sh --help  # Report modes and required arguments
```

## Transformer comparison

Compare DeBERTa-v3-small, DeBERTa-v3-base, RoBERTa-base and RoBERTa-large,
each with Q-only and Q+Product: eight configurations, seed 42.

Prepare the data and model downloads, then submit training:

```bash
conda activate humor
python src/train_transformer_comparison.py --prepare-only
sbatch train_sbatch.sh compare --train
```

After the job completes, generate the table:

```bash
bash train_sbatch.sh compare
```

Output: `results/transformer_comparison/comparison.md`.

## RoBERTa-large ablation

Run Control, +INC, +SUB and +INC+SUB with RoBERTa-large Q+Product, seed 42.
After the comparison has completed, prepare auxiliary data and submit training:

```bash
python src/evaluate_transformer_ablation.py --prepare-only
sbatch train_sbatch.sh ablation --train
```

The job trains INC/SUB when needed and generates the four-run table.
To display the completed table again:

```bash
bash train_sbatch.sh ablation
```

Outputs: `results/roberta_large_ablation_seed42/ablation.md` and
`results/roberta_large_ablation_seed42/ablation_results.csv`.

Training uses the resources and `logs/job_<JOB_ID>.out` / `.err` paths in
`train_sbatch.sh`. Activate `humor` before submitting. Run
`bash train_sbatch.sh --help` for other options.

## Monitor a job

```bash
squeue -u "$USER"
tail -f logs/job_<JOB_ID>.out
scancel <JOB_ID>
```
