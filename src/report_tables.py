"""Write the report tables used in the paper from completed run records.

Training still produces the numbers. This module only reshapes saved metrics
into Table 1 (F1), Table 2 (accuracy), the biased-unbiased delta table, the
classical-vs-DeBERTa summary, the backbone comparison, and the RoBERTa ablation.
"""

from pathlib import Path

import pandas as pd


BASELINE_MODELS = (
    "CNN_Q",
    "CNN_Q+T",
    "CNN_INC_Q+T",
    "CNN_SUB_Q+T",
    "CNN_INC_SUB_Q+T",
    "LSTM_Q",
    "LSTM_Q+T",
    "LSTM_INC_Q+T",
    "LSTM_SUB_Q+T",
    "LSTM_INC_SUB_Q+T",
)
DELTA_MODELS = (
    "CNN_Q",
    "CNN_Q+T",
    "CNN_INC_Q+T",
    "CNN_SUB_Q+T",
    "CNN_INC_SUB_Q+T",
)
DATASETS = ("Biased_PQA", "Unbiased_PQA")
EPOCHS = (100, 1000)

# Unbiased 1000-epoch rows cited next to the three DeBERTa runs.
CLASSICAL_PICKS = (
    ("Classical Baseline (Ziser et al.)", "LSTM", "Q + T + INC", "LSTM_INC_Q+T"),
    ("Classical Baseline (Ziser et al.)", "CNN", "Q + T + SUB", "CNN_SUB_Q+T"),
)


def _cell(frame, model, epochs, dataset, column):
    hit = frame[
        (frame["Model Architecture"] == model)
        & (frame["Epochs"] == epochs)
        & (frame["Dataset"] == dataset)
    ]
    if hit.empty:
        return None
    return hit.iloc[0][column]


def _wide(frame, column, digits):
    rows = []
    for model in BASELINE_MODELS:
        row = {"Model": model}
        for epochs in EPOCHS:
            for dataset in DATASETS:
                value = _cell(frame, model, epochs, dataset, column)
                row[(epochs, dataset)] = None if value is None else round(float(value), digits)
        rows.append(row)
    wide = pd.DataFrame(rows)
    wide.columns = pd.MultiIndex.from_tuples(
        [("Model", "")] + [(epochs, dataset) for epochs in EPOCHS for dataset in DATASETS]
    )
    return wide


def f1_table(frame):
    """Table 1. Positive-class F1, four decimals."""
    return _wide(frame, "F1-Score", 4)


def accuracy_table(frame):
    """Table 2. Test accuracy in percent, two decimals."""
    return _wide(frame, "Test Accuracy (%)", 2)


def delta_table(frame):
    """CNN feature-variant accuracy and Biased - Unbiased delta."""
    rows = []
    for model in DELTA_MODELS:
        row = {"Model Architecture": model}
        for epochs in EPOCHS:
            biased = _cell(frame, model, epochs, "Biased_PQA", "Test Accuracy (%)")
            unbiased = _cell(frame, model, epochs, "Unbiased_PQA", "Test Accuracy (%)")
            row[f"{epochs} Ep Biased Acc (%)"] = None if biased is None else round(float(biased), 2)
            row[f"{epochs} Ep Unbiased Acc (%)"] = None if unbiased is None else round(float(unbiased), 2)
            if biased is None or unbiased is None:
                row[f"{epochs} Ep Delta"] = None
            else:
                row[f"{epochs} Ep Delta"] = round(float(biased) - float(unbiased), 2)
        rows.append(row)
    return pd.DataFrame(rows)


def deberta_summary(baselines, deberta_rows):
    """Classical unbiased-1000 picks plus DeBERTa Runs 1-3."""
    rows = []
    for name, encoder, signals, key in CLASSICAL_PICKS:
        acc = _cell(baselines, key, 1000, "Unbiased_PQA", "Test Accuracy (%)")
        f1 = _cell(baselines, key, 1000, "Unbiased_PQA", "F1-Score")
        rows.append({
            "Model": name,
            "Text Encoder": encoder,
            "Engineered Signals": signals,
            "Test Accuracy (%)": None if acc is None else round(float(acc), 2),
            "F1": None if f1 is None else round(float(f1), 4),
        })
    signal_by_run = {
        1: "Text-only Sequences",
        2: "Text-only Sequences",
        3: "Text Sequences + INC + SUB",
    }
    for record in deberta_rows:
        run = int(record["run"])
        rows.append({
            "Model": f"DeBERTa Run {run}",
            "Text Encoder": "Transformer",
            "Engineered Signals": signal_by_run[run],
            "Test Accuracy (%)": round(float(record["accuracy"]), 2),
            "F1": round(float(record["f1"]), 4),
        })
    return pd.DataFrame(rows)


def backbone_table(rows):
    """BACKBONE / INPUT / TEST ACCURACY / MEAN MACRO-F1.

    ``rows`` items need backbone, input, and either a list of per-seed
    accuracies plus macro-F1s, or pre-aggregated mean_accuracy / accuracy_sd /
    mean_macro_f1.
    """
    from statistics import mean, stdev

    table = []
    for row in rows:
        if "accuracies" in row:
            accuracies = list(row["accuracies"])
            f1s = list(row["macro_f1s"])
            acc_mean = mean(accuracies)
            acc_sd = stdev(accuracies) if len(accuracies) > 1 else 0.0
            f1_mean = mean(f1s)
        else:
            acc_mean = float(row["mean_accuracy"])
            acc_sd = float(row.get("accuracy_sd", 0.0))
            f1_mean = float(row["mean_macro_f1"])
        table.append({
            "BACKBONE": row["backbone"],
            "INPUT": row["input"],
            "TEST ACCURACY": f"{acc_mean:.2%} ± {acc_sd * 100:.2f}",
            "MEAN MACRO-F1": round(f1_mean, 4),
        })
    return pd.DataFrame(table)


def roberta_ablation_table(rows):
    """ROBERTA-LARGE / REPORT LABEL / TEST ACCURACY.

    ``rows`` is an ordered list of (configuration, report_label, accuracy).
    """
    return pd.DataFrame([
        {
            "ROBERTA-LARGE": configuration,
            "REPORT LABEL": label,
            "TEST ACCURACY": f"{float(accuracy):.2%}",
        }
        for configuration, label, accuracy in rows
    ])


def write_baseline_tables(records, results_dir):
    """Persist Table 1, Table 2, and the CNN delta table from live baseline runs."""
    frame = pd.DataFrame(records)
    required = {"Model Architecture", "Epochs", "Dataset", "F1-Score", "Test Accuracy (%)"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Baseline records missing columns: {sorted(missing)}")

    out = Path(results_dir)
    out.mkdir(parents=True, exist_ok=True)
    f1 = f1_table(frame)
    acc = accuracy_table(frame)
    delta = delta_table(frame)
    f1.to_csv(out / "table1_baseline_f1.csv")
    acc.to_csv(out / "table2_baseline_accuracy.csv")
    delta.to_csv(out / "table_baseline_accuracy_delta.csv", index=False)
    try:
        with pd.ExcelWriter(out / "baseline_report_tables.xlsx", engine="openpyxl") as writer:
            f1.to_excel(writer, sheet_name="Table1_F1")
            acc.to_excel(writer, sheet_name="Table2_Accuracy")
            delta.to_excel(writer, sheet_name="Accuracy_Delta", index=False)
    except Exception:
        pass
    return out


def append_deberta_run(results_dir, run, accuracy_percent, f1, **extra):
    """Append one DeBERTa run so the classical-vs-DeBERTa table can be rebuilt."""
    path = Path(results_dir) / "deberta_runs.csv"
    row = {"run": int(run), "accuracy": float(accuracy_percent), "f1": float(f1), **extra}
    frame = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=["run", "accuracy", "f1"])
    frame = frame[frame["run"] != row["run"]]
    frame = pd.concat([frame, pd.DataFrame([row])], ignore_index=True)
    frame.to_csv(path, index=False)
    return path
