"""Shared PQA loading for the DeBERTa runs and the classical baselines.

The released CSVs contain 395 exact duplicate rows (210 humorous + 185
non-humorous, identical question/title/label). A row-level 70/15/15 split puts
79 of those duplicates in both train and test, which silently inflates test
accuracy. :func:`load_pqa` de-duplicates before splitting by default and reports
how many rows were removed, so the leakage cannot recur unnoticed.
"""

import os

import pandas as pd

DATASETS = ("biased", "unbiased")
RAW_TOTALS = {"humorous": 9571, "non_humorous": 9571, "total": 19142}


def _read(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset file missing: {path}")
    return pd.read_csv(path)


def _clean(frame, label):
    question_col = "question"
    title_col = "product_description"
    if question_col not in frame.columns or title_col not in frame.columns:
        raise ValueError(
            f"Expected columns '{question_col}' and '{title_col}', got {list(frame.columns)}"
        )
    return pd.DataFrame({
        "question": frame[question_col].fillna("").astype(str).str.strip(),
        "title": frame[title_col].fillna("").astype(str).str.strip(),
        "label": int(label),
    })


def load_pqa(data_dir, dataset="unbiased", dedup=True, drop_missing_title=True):
    """Load Humorous + (Biased | Unbiased) into one frame.

    ``dedup`` removes exact duplicate (question, title, label) rows before any
    train/test split. ``drop_missing_title`` removes the 24 rows whose product
    description is blank, which carry no product context for INC/SUB.
    """
    if dataset not in DATASETS:
        raise ValueError(f"dataset must be one of {DATASETS}, got {dataset!r}")

    humorous = _clean(_read(os.path.join(data_dir, "Humorous.csv")), 1)
    negative_file = (
        "Non-humorous-biased.csv" if dataset == "biased" else "Non-humorous-unbiased.csv"
    )
    negative_path = os.path.join(data_dir, negative_file)
    if dataset == "biased" and not os.path.exists(negative_path):
        # Published S3 key keeps the original "humours" typo.
        negative_path = os.path.join(data_dir, "Non-humours-biased.csv")
    negative = _clean(_read(negative_path), 0)

    if len(humorous) != RAW_TOTALS["humorous"] or len(negative) != RAW_TOTALS["non_humorous"]:
        raise ValueError(
            f"Expected {RAW_TOTALS['humorous']} humorous and {RAW_TOTALS['non_humorous']} "
            f"non-humorous rows, got {len(humorous)} and {len(negative)}"
        )

    frame = pd.concat([humorous, negative], ignore_index=True)
    dropped = {}
    if drop_missing_title:
        before = len(frame)
        frame = frame[(frame["question"] != "") & (frame["title"] != "")].reset_index(drop=True)
        dropped["missing_question_or_title"] = before - len(frame)
    if dedup:
        before = len(frame)
        frame = frame.drop_duplicates(["question", "title", "label"]).reset_index(drop=True)
        dropped["duplicate_rows"] = before - len(frame)

    counts = frame["label"].value_counts().to_dict()
    if len(counts) != 2:
        raise ValueError(f"{dataset}: both classes are required, got {counts}")
    print(
        f"[data] {dataset}: {len(frame)} rows "
        f"(humorous {counts.get(1, 0)} / non-humorous {counts.get(0, 0)}); "
        f"dropped {dropped or 'nothing'}"
    )
    return frame
