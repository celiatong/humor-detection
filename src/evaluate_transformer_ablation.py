"""Train/report four RoBERTa-large ablations, or replay the old archive."""

import argparse
import ast
from collections import Counter
from contextlib import closing
import csv
import gzip
import hashlib
import html
import io
import json
import math
import os
from pathlib import Path
import random
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from urllib.request import Request, urlopen

from evaluate_transformer_results import (
    SEEDS, SELECTION_RULE, check_hash, read_json, read_labels, select_winner, verified_scores,
    make_current_comparison, score_predictions,
)
from train_transformer_comparison import sha256
from train_transformer_pytorch import load_auxiliary_features, load_splits, normalize
from train_transformer_pytorch import metrics


PROJECT = Path(__file__).resolve().parents[1]
SETTINGS = ("control", "inc", "sub", "inc-sub")
LABELS = ("Control", "+INC", "+SUB", "+INC+SUB")
ACTIVE = {"control": (), "inc": ("inc",), "sub": ("sub",), "inc-sub": ("inc", "sub")}
TOKEN_PATTERN = r"\w+|[^\w\s]"
CATEGORIES = ("Beauty", "Electronics", "Home_and_Kitchen", "Toys_and_Games", "Sports_and_Outdoors")
AUX_PROFILE = {"inc_train_per_category": 20000, "inc_val_per_category": 5000,
               "sub_products_per_category": 4000, "sub_val_products_per_category": 800,
               "sub_metadata_limit": 200000, "sub_review_limit": 500000,
               "minimum_words": 5, "vocabulary_words": 10000, "embedding_dim": 300,
               "inc_epochs": 20, "sub_epochs": 10, "inc_batch_size": 64,
               "sub_batch_size": 32, "hidden_dim": 64, "patience": 3,
               "text_normalization": "HTML strip, NFKC, casefold, collapse whitespace"}


def clean_text(value):
    if isinstance(value, list):
        value = " ".join(str(item) for item in value if item is not None)
    return " ".join(re.sub(r"<[^>]+>", " ", html.unescape(str(value or ""))).split())


def text_key(value):
    return normalize(clean_text(value))


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def verify_files(directory, record):
    for filename, digest in record["files_sha256"].items():
        check_hash(directory / filename, digest)


def download(url, path):
    marker = path.with_name(path.name + ".download.json")
    if path.exists():
        record = read_json(marker)
        if record["url"] != url:
            raise ValueError(f"Download URL changed: {path}")
        check_hash(path, record["sha256"])
        return record
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    start = temporary.stat().st_size if temporary.exists() else 0
    headers = {"User-Agent": "Mozilla/5.0"}
    if start:
        headers["Range"] = f"bytes={start}-"
    print("Downloading:", url, flush=True)
    with urlopen(Request(url, headers=headers), timeout=120) as response:
        append = bool(start and response.status == 206)
        total = (start if append else 0) + int(response.headers.get("Content-Length", 0))
        with temporary.open("ab" if append else "wb") as stream:
            for block in iter(lambda: response.read(1024 * 1024), b""):
                stream.write(block)
    if temporary.stat().st_size == 0 or (total and temporary.stat().st_size != total):
        raise ValueError(f"Incomplete download: {temporary}")
    temporary.rename(path)
    record = {"url": url, "sha256": sha256(path), "bytes": path.stat().st_size}
    save_json(marker, record)
    return record


def read_records(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                record = ast.literal_eval(line)
            if not isinstance(record, dict):
                raise ValueError(f"Invalid record in {path}")
            yield record


def stream_records(url, limit, log):
    digest = hashlib.sha256()
    log.update(url=url, rows=0)
    print("Streaming bounded prefix:", url, flush=True)
    with urlopen(Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=120) as response:
        with gzip.GzipFile(fileobj=response) as stream:
            for number in range(1, limit + 1):
                line = stream.readline()
                if not line:
                    break
                digest.update(line)
                log["rows"] = number
                if number % 100000 == 0:
                    print(f"  scanned {number:,} records", flush=True)
                yield json.loads(line)
    log["prefix_sha256"] = digest.hexdigest()


def save_dataset(directory, tables, signature, sources):
    directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".aux-data-", dir=directory.parent) as temporary:
        staging = Path(temporary) / "dataset"
        staging.mkdir()
        for name, frame in tables.items():
            frame.to_csv(staging / f"{name}.csv", index=False, lineterminator="\n")
        save_json(staging / "manifest.json", {
            "signature": signature, "sources": sources,
            "rows": {name: len(frame) for name, frame in tables.items()},
            "files_sha256": {f"{name}.csv": sha256(staging / f"{name}.csv") for name in tables},
        })
        staging.rename(directory)


def cached_dataset(directory, signature):
    if not directory.exists():
        return False
    record = read_json(directory / "manifest.json")
    if record["signature"] != signature:
        raise ValueError(f"Auxiliary data settings changed: {directory}; use a new --aux-dir")
    verify_files(directory, record)
    return True


def prepare_sub(root, signature, excluded):
    import pandas as pd

    directory = root / "sub_data"
    if cached_dataset(directory, signature):
        return
    used_products, used_texts = set(), set()
    tables, sources = {"train": [], "validation": []}, {}
    categories = ("All_Beauty", *CATEGORIES[1:])
    base = "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw"
    for index, category in enumerate(categories):
        cache = root / "sub_samples" / f"{category}.json"
        if cache.exists():
            saved = read_json(cache)
            if saved["signature"] != signature:
                raise ValueError(f"Changed SUB sampling settings: {cache}")
            pairs, scan = saved["pairs"], saved["scan"]
        else:
            descriptions, matches, scan = {}, {}, {"metadata": {}, "reviews": {}}
            with closing(stream_records(f"{base}/meta_categories/meta_{category}.jsonl.gz",
                                        AUX_PROFILE["sub_metadata_limit"], scan["metadata"])) as records:
                for row in records:
                    product, text = row.get("parent_asin"), clean_text(row.get("description"))
                    if (product and product not in used_products and product not in descriptions
                        and len(text.split()) >= AUX_PROFILE["minimum_words"] and text_key(text) not in excluded):
                        descriptions[product] = text
            with closing(stream_records(f"{base}/review_categories/{category}.jsonl.gz",
                                        AUX_PROFILE["sub_review_limit"], scan["reviews"])) as records:
                for row in records:
                    product, review = row.get("parent_asin"), clean_text(row.get("text"))
                    if (product in descriptions and product not in matches
                        and len(review.split()) >= AUX_PROFILE["minimum_words"]
                        and review != descriptions[product] and text_key(review) not in excluded):
                        matches[product] = {"parent_asin": product, "description": descriptions[product],
                                            "review": review, "category": category}
            candidates = list(matches.values())
            random.Random(42 + index).shuffle(candidates)
            pairs, selected_texts = [], set(used_texts)
            for pair in candidates:
                keys = {text_key(pair["description"]), text_key(pair["review"])}
                if len(keys) != 2 or keys & selected_texts:
                    continue
                pairs.append(pair)
                selected_texts.update(keys)
                if len(pairs) == AUX_PROFILE["sub_products_per_category"]:
                    break
            if len(pairs) != AUX_PROFILE["sub_products_per_category"]:
                raise ValueError(f"{category}: found {len(pairs)} unique SUB products; required {AUX_PROFILE['sub_products_per_category']}")
            save_json(cache, {"signature": signature, "pairs": pairs, "scan": scan})
        if len(pairs) != AUX_PROFILE["sub_products_per_category"]:
            raise ValueError(f"Incomplete SUB sample: {category}")
        sources[category] = {"sample_sha256": sha256(cache), "scan": scan}
        for pair in pairs:
            keys = {text_key(pair["description"]), text_key(pair["review"])}
            if pair["parent_asin"] in used_products or len(keys) != 2 or keys & (used_texts | excluded):
                raise ValueError("Duplicate or excluded SUB product/text")
            used_products.add(pair["parent_asin"])
            used_texts.update(keys)
        random.Random(42 + index).shuffle(pairs)
        boundary = AUX_PROFILE["sub_val_products_per_category"]
        for split, chosen in (("validation", pairs[:boundary]), ("train", pairs[boundary:])):
            for pair in chosen:
                for label, source in ((0, "description"), (1, "review")):
                    tables[split].append({"parent_asin": pair["parent_asin"], "text": pair[source],
                                          "label": label, "source": source, "category": category})
        print(f"SUB {category}: {len(pairs):,} matched products", flush=True)
    for rows in tables.values():
        random.Random(42).shuffle(rows)
    save_dataset(directory, {name: pd.DataFrame(rows) for name, rows in tables.items()}, signature, sources)


def make_pairs(source, seed):
    import numpy as np
    import pandas as pd

    positive = source[["question", "product_description", "product_group", "asin", "category"]].copy()
    positive["question_group"], positive["pair_label"] = positive["product_group"], 1
    positive["question_asin"], positive["product_asin"] = positive["asin"], positive["asin"]
    parts, rng = [positive], np.random.default_rng(seed)
    for category in CATEGORIES:
        group = positive.loc[positive["category"] == category].reset_index(drop=True)
        keys = group["product_group"].to_numpy()
        if len(set(keys)) < 2:
            raise ValueError(f"{category}: not enough distinct INC products")
        indices = rng.integers(0, len(group), size=len(group))
        same = keys[indices] == keys
        while same.any():
            indices[same] = rng.integers(0, len(group), size=int(same.sum()))
            same = keys[indices] == keys
        negative = group.copy()
        negative["product_description"] = group.iloc[indices]["product_description"].to_numpy()
        negative["product_group"] = keys[indices]
        negative["product_asin"] = group.iloc[indices]["asin"].to_numpy()
        negative["pair_label"] = 0
        parts.append(negative)
    return pd.concat(parts, ignore_index=True).sample(frac=1, random_state=seed).reset_index(drop=True)


def prepare_inc(root, signature, excluded):
    import pandas as pd
    from sklearn.model_selection import GroupShuffleSplit

    directory = root / "inc_data"
    if cached_dataset(directory, signature):
        return
    base = "https://mcauleylab.ucsd.edu/public_datasets/data/amazon"
    paths, sources, titles, blocked = {}, {}, {}, set()
    for category in CATEGORIES:
        for kind, remote in (("qa", "qa"), ("meta", "categoryFiles")):
            path = root / "raw/inc_pqa" / f"{kind}_{category}.json.gz"
            sources[path.name] = download(f"{base}/{remote}/{path.name}", path)
            paths[kind, category] = path
        for row in read_records(paths["meta", category]):
            asin, title = str(row.get("asin") or "").strip(), clean_text(row.get("title"))
            if asin and title:
                titles.setdefault(asin, title)
                if text_key(title) in excluded:
                    blocked.add(asin)
        print(f"INC metadata {category}: {len(titles):,} products indexed", flush=True)
    rows = []
    for category in CATEGORIES:
        for row in read_records(paths["qa", category]):
            asin, question = str(row.get("asin") or "").strip(), clean_text(row.get("question"))
            if (asin in titles and asin not in blocked and question and text_key(question) not in excluded
                and text_key(titles[asin]) not in excluded):
                rows.append({"question": question, "question_key": text_key(question), "asin": asin,
                             "product_description": titles[asin], "product_group": text_key(titles[asin]), "category": category})
    source = pd.DataFrame(rows)
    if source.empty:
        raise ValueError("No eligible INC question/product pairs")
    counts = source.groupby("question_key")["product_group"].transform("nunique")
    source = source.loc[counts == 1].drop_duplicates("question_key").reset_index(drop=True)
    selected = None
    for tr, va in GroupShuffleSplit(n_splits=50, test_size=0.2, random_state=42).split(source, groups=source["product_group"]):
        pools = {"train": source.iloc[tr], "validation": source.iloc[va]}
        quotas = {"train": AUX_PROFILE["inc_train_per_category"], "validation": AUX_PROFILE["inc_val_per_category"]}
        if all((pool["category"] == category).sum() >= quotas[split]
               for split, pool in pools.items() for category in CATEGORIES):
            selected = {split: pd.concat([
                pool.loc[pool["category"] == category].sample(n=quotas[split], random_state=42 + index + (100 if split == "validation" else 0))
                for index, category in enumerate(CATEGORIES)
            ], ignore_index=True) for split, pool in pools.items()}
            break
    if selected is None:
        raise ValueError("Not enough disjoint INC products to meet the fixed per-category quotas")
    for key in ("asin", "product_group", "question_key"):
        if set(selected["train"][key]) & set(selected["validation"][key]):
            raise ValueError(f"INC auxiliary train/validation overlap: {key}")
    tables = {f"{split}_source": frame for split, frame in selected.items()}
    tables.update({f"{split}_pairs": make_pairs(frame, 42 + index)
                   for index, (split, frame) in enumerate(selected.items())})
    save_dataset(directory, tables, signature, sources)


def prepare_vectors(root):
    import numpy as np
    import pandas as pd
    import torch

    outputs = {name: root / f"{name}_vectors.pt" for name in ("inc", "sub")}
    source_paths = {"inc": root / "inc_data/train_source.csv", "sub": root / "sub_data/train.csv"}
    matrices, vocabs = {}, {}
    for name in outputs:
        counts = Counter()
        frame = pd.read_csv(source_paths[name], dtype=str, keep_default_na=False)
        for column in (("question", "product_description") if name == "inc" else ("text",)):
            for text in frame[column]:
                counts.update(re.findall(TOKEN_PATTERN, text.lower()))
        vocab = {"<PAD>": 0, "<UNK>": 1}
        for token, _ in counts.most_common(AUX_PROFILE["vocabulary_words"]):
            if token not in vocab:
                vocab[token] = len(vocab)
        vocabs[name] = vocab
        matrices[name] = torch.randn(len(vocab), AUX_PROFILE["embedding_dim"], generator=torch.Generator().manual_seed(42)) * 0.02
        matrices[name][0].zero_()
    vector_file = root / "raw/wiki.en.vec"
    downloaded = download("https://dl.fbaipublicfiles.com/fasttext/vectors-wiki/wiki.en.vec", vector_file)
    targets = {}
    for name, vocab in vocabs.items():
        for token, index in vocab.items():
            if index >= 2:
                targets.setdefault(token.encode("utf-8"), []).append((name, index))
    found, digest = {name: 0 for name in outputs}, hashlib.sha256()
    with vector_file.open("rb") as stream:
        header = stream.readline()
        digest.update(header)
        total, dimensions = map(int, header.split())
        if dimensions != AUX_PROFILE["embedding_dim"]:
            raise ValueError("Wrong FastText vector dimension")
        scanned = 0
        for line in stream:
            digest.update(line)
            if not line.strip():
                continue
            scanned += 1
            word, _, text = line.rstrip(b"\r\n").partition(b" ")
            matches = targets.pop(word, None)
            if matches:
                vector = np.fromstring(text.decode("ascii"), sep=" ", dtype=np.float32)
                if vector.shape != (dimensions,) or not np.isfinite(vector).all():
                    raise ValueError("Invalid FastText vector")
                for name, index in matches:
                    matrices[name][index] = torch.from_numpy(vector)
                    found[name] += 1
            if scanned % 500000 == 0:
                print(f"FastText: {scanned:,}/{total:,}; matched {found}", flush=True)
    if scanned != total or digest.hexdigest() != downloaded["sha256"]:
        raise ValueError("FastText file changed or has an incorrect row count")
    for name, path in outputs.items():
        torch.save({"vocab": vocabs[name], "embedding_matrix": matrices[name],
                    "train_source_sha256": sha256(source_paths[name]), "fasttext_sha256": downloaded["sha256"],
                    "pretrained_word_coverage": found[name] / max(len(vocabs[name]) - 2, 1)}, path)


def prepare_auxiliary(root, splits, hashes):
    import torch

    signature = {"humor_csv_sha256": hashes, "profile": AUX_PROFILE, "seed": 42}
    marker = root / "prepared.json"
    if marker.exists():
        record = read_json(marker)
        if record["signature"] != signature:
            raise ValueError("Auxiliary preparation settings changed; use a new --aux-dir")
        verify_files(root, record)
        print("Verified existing auxiliary preparation:", root, flush=True)
        return
    root.mkdir(parents=True, exist_ok=True)
    excluded = {text_key(row[column]) for rows in splits.values() for row in rows
                for column in ("question", "product_description")}
    excluded.discard("")
    prepare_sub(root, signature, excluded)
    prepare_inc(root, signature, excluded)
    prepare_vectors(root)
    artifacts = [root / f"{name}_vectors.pt" for name in ("inc", "sub")]
    for directory in (root / "inc_data", root / "sub_data"):
        artifacts.extend(directory.glob("*.csv"))
        artifacts.append(directory / "manifest.json")
    for name in ("inc", "sub"):
        cache = torch.load(root / f"{name}_vectors.pt", map_location="cpu", weights_only=True)
        print(f"{name.upper()} FastText coverage: {cache['pretrained_word_coverage']:.2%}", flush=True)
    save_json(marker, {"signature": signature, "files_sha256": {
        str(path.relative_to(root)).replace(os.sep, "/"): sha256(path) for path in artifacts
    }})


def check_prepared(root, hashes):
    record = read_json(root / "prepared.json")
    if record["signature"] != {"humor_csv_sha256": hashes, "profile": AUX_PROFILE, "seed": 42}:
        raise ValueError("Auxiliary preparation belongs to different CSVs/settings; use a new --aux-dir")
    verify_files(root, record)


def new_aux_model(vectors, cfg, name):
    import torch
    from torch import nn
    from torch.nn.utils.rnn import pack_padded_sequence

    class Auxiliary(nn.Module):
        def __init__(self):
            super().__init__()
            self.recurrent_name = "encoder" if name == "inc" else "lstm"
            self.embedding = (nn.Embedding.from_pretrained(vectors.clone(), freeze=True, padding_idx=cfg["pad_id"])
                              if name == "inc" else nn.Embedding(len(vectors), cfg["embedding_dim"], padding_idx=cfg["pad_id"]))
            setattr(self, self.recurrent_name, nn.LSTM(cfg["embedding_dim"], cfg["hidden_dim"], batch_first=True))
            self.dropout = nn.Dropout(cfg["dropout"])
            self.classifier = nn.Linear(cfg["hidden_dim"], 1)
            if name == "sub":
                with torch.no_grad():
                    self.embedding.weight.copy_(vectors)

        def encode(self, ids, lengths):
            packed = pack_padded_sequence(self.embedding(ids), lengths.cpu(), batch_first=True, enforce_sorted=False)
            return getattr(self, self.recurrent_name)(packed)[1][0][-1]

        def forward(self, *inputs):
            representation = self.encode(inputs[0], inputs[1])
            if name == "inc":
                representation = (representation - self.encode(inputs[2], inputs[3])).abs()
            return self.classifier(self.dropout(representation)).squeeze(-1)

    return Auxiliary()


def train_auxiliary(root, name, device):
    import numpy as np
    import pandas as pd
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
    cache_path = root / f"{name}_vectors.pt"
    cache = torch.load(cache_path, map_location="cpu", weights_only=True)
    paths = {split: root / ("inc_data" if name == "inc" else "sub_data") / (
        f"{split}_pairs.csv" if name == "inc" else f"{split}.csv"
    ) for split in ("train", "validation")}
    config = {"seed": 42, "embedding_dim": AUX_PROFILE["embedding_dim"], "hidden_dim": AUX_PROFILE["hidden_dim"],
              "dropout": 0.3, "max_length": 64 if name == "inc" else 128, "pad_id": 0, "unk_id": 1,
              "freeze_embeddings": name == "inc", "tokenizer_pattern": TOKEN_PATTERN, "lowercase": True,
              "learning_rate": 0.001, "batch_size": AUX_PROFILE[f"{name}_batch_size"],
              "max_epochs": AUX_PROFILE[f"{name}_epochs"], "patience": AUX_PROFILE["patience"],
              "selection_metric": "validation_macro_f1", "embedding_cache_sha256": sha256(cache_path),
              "train_csv_sha256": sha256(paths["train"]), "validation_csv_sha256": sha256(paths["validation"]),
              "auxiliary_preparation_sha256": sha256(root / "prepared.json")}
    if name == "inc":
        config.update(model_type="siamese_lstm_absolute_difference",
                      pair_label_meaning={"0": "mismatched_product", "1": "original_product"})
    else:
        config.update(embedding_initialization="fasttext_wikipedia", labels={"0": "description proxy", "1": "review proxy"})
    directory = root / "checkpoints" / name
    best_path, last_path = directory / "best.pt", directory / "last.pt"
    completed = directory / "completed.json"
    if completed.exists():
        record = read_json(completed)
        if record["config"] != config:
            raise ValueError(f"Changed {name.upper()} training inputs/settings; use a new --aux-dir")
        check_hash(best_path, record["best_sha256"])
        print(f"Reused trained {name.upper()} seed-42 checkpoint:", best_path, flush=True)
        return best_path
    if directory.exists() and not last_path.exists():
        raise ValueError(f"Incomplete auxiliary checkpoint directory: {directory}; preserve it and use a new --aux-dir")
    directory.mkdir(parents=True, exist_ok=True)
    model = new_aux_model(cache["embedding_matrix"], config, name).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    generator = torch.Generator().manual_seed(42)
    datasets = {}
    saved_tokenizer = {"config": config, "vocab": cache["vocab"]}
    for split, path in paths.items():
        frame = pd.read_csv(path, dtype=str, keep_default_na=False)
        first, lengths = encode_texts(frame["question" if name == "inc" else "text"].tolist(), saved_tokenizer)
        inputs = [first, lengths]
        if name == "inc":
            inputs.extend(encode_texts(frame["product_description"].tolist(), saved_tokenizer))
        labels = torch.tensor(frame["pair_label" if name == "inc" else "label"].astype(int).tolist(), dtype=torch.float32)
        if set(labels.tolist()) != {0.0, 1.0}:
            raise ValueError(f"{name.upper()} {split}: both auxiliary labels are required")
        datasets[split] = TensorDataset(*inputs, labels)
    loaders = {split: DataLoader(dataset, batch_size=config["batch_size"], shuffle=split == "train",
                                generator=generator if split == "train" else None)
               for split, dataset in datasets.items()}
    history, best, stale, first_epoch = [], -1.0, 0, 1
    if last_path.exists():
        last = torch.load(last_path, map_location="cpu", weights_only=True)
        if last["config"] != config:
            raise ValueError(f"Changed {name.upper()} resume settings; use a new --aux-dir")
        model.load_state_dict(last["model_state_dict"], strict=True)
        optimizer.load_state_dict(last["optimizer_state_dict"])
        history, best, stale, first_epoch = last["history"], last["best"], last["stale"], last["epoch"] + 1
        generator.set_state(last["generator_state"])
        torch.set_rng_state(last["torch_rng_state"])
        if device == "cuda":
            torch.cuda.set_rng_state_all(last["cuda_rng_state"])
        print(f"Resuming {name.upper()} at epoch {first_epoch}", flush=True)
    for epoch in range(first_epoch, config["max_epochs"] + 1):
        if stale >= config["patience"]:
            break
        results = {}
        for split, loader in loaders.items():
            training = split == "train"
            model.train(training)
            actual, predicted, loss_sum = [], [], 0.0
            with torch.set_grad_enabled(training):
                for step, batch in enumerate(loader, 1):
                    inputs = [tensor.to(device) if index % 2 == 0 else tensor for index, tensor in enumerate(batch[:-1])]
                    target = batch[-1].to(device)
                    if training:
                        optimizer.zero_grad(set_to_none=True)
                    logits = model(*inputs)
                    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, target)
                    if not torch.isfinite(loss).item():
                        raise ValueError(f"Non-finite {name.upper()} {split} loss")
                    if training:
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        optimizer.step()
                    loss_sum += loss.item() * len(target)
                    actual.extend(target.long().tolist())
                    predicted.extend((logits.detach() >= 0).long().tolist())
                    if training and step % 500 == 0:
                        print(f"{name.upper()} epoch {epoch}: batch {step}/{len(loader)}", flush=True)
            results[split] = {**metrics(actual, predicted), "loss": loss_sum / len(actual)}
        history.append({"epoch": epoch, **results})
        improved = results["validation"]["macro_f1"] > best
        best = results["validation"]["macro_f1"] if improved else best
        stale = 0 if improved else stale + 1
        if improved:
            temporary = best_path.with_suffix(".pt.tmp")
            torch.save({"model_state_dict": model.state_dict(), "vocab": cache["vocab"], "config": config,
                        "epoch": epoch, "validation": results["validation"]}, temporary)
            temporary.replace(best_path)
        temporary = last_path.with_suffix(".pt.tmp")
        torch.save({"model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
                    "config": config, "history": history, "epoch": epoch, "best": best, "stale": stale,
                    "generator_state": generator.get_state(), "torch_rng_state": torch.get_rng_state(),
                    "cuda_rng_state": torch.cuda.get_rng_state_all() if device == "cuda" else []}, temporary)
        temporary.replace(last_path)
        save_json(directory / "history.json", history)
        print(f"{name.upper()} epoch {epoch}: val accuracy={results['validation']['accuracy']:.2%}, "
              f"macro-F1={results['validation']['macro_f1']:.4f}, patience={stale}/{config['patience']}", flush=True)
    check = torch.load(best_path, map_location="cpu", weights_only=True)
    save_json(completed, {"config": config, "best_sha256": sha256(best_path), "best_epoch": check["epoch"]})
    return best_path


ABLATIONS = (
    ("control", "Question + Product", "Control", False, False),
    ("with_inc", "with_inc", "+INC", True, False),
    ("with_sub", "with_sub", "+SUB", False, True),
    ("with_inc_sub", "with_inc_sub", "+INC+SUB", True, True),
)


def make_ablation(selection_path, cross_dataset, test_csv):
    selection = read_json(selection_path)
    if selection["seeds"] != list(SEEDS) or selection["selection_rule"] != SELECTION_RULE:
        raise ValueError("Expected a selection from the three-seed Transformer comparison")
    winner = select_winner(selection["candidates"])
    if selection["winner"] != winner:
        raise ValueError("The saved winner does not match the comparison ranking")
    if (winner["backbone"], winner["input"]) != ("roberta_large", "qproduct"):
        raise ValueError(f"No archived ablations for {winner['backbone']} ({winner['input']})")

    fusion_run = read_json(cross_dataset / "execution.json")
    test_hash = fusion_run["data_sha256"]["unbiased"]["test"]
    if selection["test_csv_sha256"] != test_hash:
        raise ValueError("The comparison and ablation use different test splits")
    check_hash(test_csv, test_hash)
    labels = read_labels(test_csv)
    checkpoints = {}
    for run in fusion_run["runs"]:
        if run["training_dataset"] == "unbiased":
            model = run["model"]
            if model in checkpoints:
                raise ValueError(f"Duplicate unbiased fusion checkpoint: {model}")
            checkpoints[model] = run

    lines = [
        "### RoBERTa-large ablation (unbiased train/test, seed 42)",
        "",
        "| ROBERTA-LARGE | REPORT LABEL | TEST ACCURACY |",
        "|---|---|---:|",
    ]
    for model, configuration, name, use_inc, use_sub in ABLATIONS:
        checkpoint = checkpoints[model]
        if (checkpoint["use_inc"], checkpoint["use_sub"]) != (use_inc, use_sub):
            raise ValueError(f"Incorrect feature flags for {model}")
        key = f"unbiased_to_unbiased_{model}"
        score = verified_scores(
            cross_dataset / f"metrics_{key}.json",
            cross_dataset / f"predictions_{key}.csv",
            labels,
            {
                "model": model, "seed": 42, "learning_rate": 1e-5,
                "training_dataset": "unbiased", "test_dataset": "unbiased",
                "test_rows": len(labels), "selected_epoch": checkpoint["validation"]["epoch"],
            },
        )
        lines.append(f"| {configuration.upper()} | {name} | {score['accuracy']:.2%} |")
    return "\n".join(lines)


def load_extractors(paths):
    import torch
    from torch import nn
    from torch.nn.utils.rnn import pack_padded_sequence

    class Encoder(nn.Module):
        def __init__(self, saved, name):
            super().__init__()
            cfg, state = saved["config"], saved["model_state_dict"]
            self.recurrent_name = "encoder" if name == "inc" else "lstm"
            self.embedding = nn.Embedding.from_pretrained(
                state["embedding.weight"], freeze=True, padding_idx=cfg["pad_id"]
            )
            setattr(self, self.recurrent_name, nn.LSTM(
                cfg["embedding_dim"], cfg["hidden_dim"], batch_first=True
            ))
            self.dropout = nn.Dropout(cfg["dropout"])
            self.classifier = nn.Linear(cfg["hidden_dim"], 1)
            self.load_state_dict(state, strict=True)
            self.eval().requires_grad_(False)

        def encode(self, ids, lengths):
            packed = pack_padded_sequence(
                self.embedding(ids), lengths.cpu(), batch_first=True, enforce_sorted=False
            )
            return getattr(self, self.recurrent_name)(packed)[1][0][-1]

    saved = {name: torch.load(path, map_location="cpu", weights_only=True)
             for name, path in paths.items()}
    for name, checkpoint in saved.items():
        cfg = checkpoint["config"]
        if cfg.get("seed") != 42 or cfg["hidden_dim"] != 64:
            raise ValueError(f"{name.upper()}: expected the existing seed-42, hidden-64 extractor")
        if cfg["max_length"] < 1:
            raise ValueError(f"{name.upper()}: invalid tokenizer length")
    inc = saved["inc"]["config"]
    if (inc.get("model_type") != "siamese_lstm_absolute_difference"
        or inc.get("pair_label_meaning", {}).get("1") != "original_product"):
        raise ValueError("INC must use the shared LSTM and predict P(original_product)")
    return {name: Encoder(checkpoint, name) for name, checkpoint in saved.items()}, saved


def encode_texts(texts, saved):
    import torch

    cfg, vocab = saved["config"], saved["vocab"]
    sequences, lengths = [], []
    for text in texts:
        text = text.lower() if cfg["lowercase"] else text
        tokens = re.findall(cfg["tokenizer_pattern"], text)[:cfg["max_length"]]
        ids = [vocab.get(token, cfg["unk_id"]) for token in tokens] or [cfg["unk_id"]]
        lengths.append(len(ids))
        sequences.append(ids + [cfg["pad_id"]] * (cfg["max_length"] - len(ids)))
    return torch.tensor(sequences, dtype=torch.long), torch.tensor(lengths, dtype=torch.long)


def check_cache(directory, signature):
    saved = read_json(directory / "manifest.json")
    if saved["signature"] != signature:
        raise ValueError("Auxiliary cache uses different CSVs or extractors; use a new --output")
    files = {f"{name}/{split}.pt" for name in ("inc", "sub") for split in ("train", "validation")}
    files.add("test_aux_features.pt")
    if set(saved["files_sha256"]) != files:
        raise ValueError("Incomplete auxiliary cache")
    for filename, digest in saved["files_sha256"].items():
        check_hash(directory / filename, digest)


def prepare_features(directory, splits, data_log, signature, models, saved, device, batch_size):
    import torch

    if directory.exists():
        check_cache(directory, signature)
    else:
        directory.parent.mkdir(parents=True, exist_ok=True)
        for model in models.values():
            model.to(device)
        with TemporaryDirectory(prefix=".ablation-features-", dir=directory.parent) as temporary:
            staging = Path(temporary) / "features"
            for name in ("inc", "sub"):
                (staging / name).mkdir(parents=True)
            for split, records in splits.items():
                parts = {"inc": [], "sub": []}
                with torch.inference_mode():
                    for start in range(0, len(records), batch_size):
                        rows = records[start:start + batch_size]
                        # Auxiliary inference receives text only, never humor labels.
                        questions = [row["question"] for row in rows]
                        products = [row["product_description"] for row in rows]
                        q, ql = encode_texts(questions, saved["inc"])
                        p, pl = encode_texts(products, saved["inc"])
                        s, sl = encode_texts(questions, saved["sub"])
                        difference = (models["inc"].encode(q.to(device), ql)
                                      - models["inc"].encode(p.to(device), pl)).abs()
                        score = models["inc"].classifier(models["inc"].dropout(difference)).sigmoid()
                        parts["inc"].append(score.cpu())
                        parts["sub"].append(models["sub"].encode(s.to(device), sl).cpu())
                values = {name: torch.cat(batches).float() for name, batches in parts.items()}
                if split != "test":
                    for name, features in values.items():
                        torch.save({
                            "features": features, "split": split,
                            "source_csv_sha256": signature["csv_sha256"][split],
                            f"{name}_checkpoint_sha256": signature["auxiliary_sha256"][name],
                            "score_meaning": "probability_of_original_product" if name == "inc" else "review_proxy_representation",
                        }, staging / name / f"{split}.pt")
                else:
                    torch.save({
                        "features": torch.cat([values["inc"], values["sub"]], dim=1),
                        "signature": {"test_csv_sha256": signature["csv_sha256"][split],
                                      **{f"{name}_checkpoint_sha256": digest
                                         for name, digest in signature["auxiliary_sha256"].items()}},
                    }, staging / "test_aux_features.pt")
                print(f"Features {split}: INC={tuple(values['inc'].shape)}, SUB={tuple(values['sub'].shape)}", flush=True)
            cache = {"signature": signature, "files_sha256": {
                str(path.relative_to(staging)).replace(os.sep, "/"): sha256(path)
                for path in staging.rglob("*.pt")
            }}
            (staging / "manifest.json").write_text(json.dumps(cache, indent=2) + "\n", encoding="utf-8")
            staging.rename(directory)
    feature_args = SimpleNamespace(ablation="inc-sub", inc_features=directory / "inc",
                                   sub_features=directory / "sub", test_features=directory / "test_aux_features.pt")
    load_auxiliary_features(feature_args, splits, data_log)


def verify_run(folder, manifest, setting, data_dir):
    config = read_json(folder / "run.json")
    history = read_json(folder / "history.json")
    result = read_json(folder / "test_metrics.json")
    for field, expected in {**manifest["settings"], "ablation": setting}.items():
        if config.get(field) != expected:
            raise ValueError(f"{folder}: different {field}")
    if config["splits"] != manifest["splits"]:
        raise ValueError(f"{folder}: CSV provenance differs")
    for split in manifest["splits"]:
        for name in ACTIVE[setting]:
            if config["feature_sources"][split][name]["checkpoint_sha256"] != manifest["auxiliary_sha256"][name]:
                raise ValueError(f"{folder}: different {name.upper()} extractor")
    if [row["epoch"] for row in history] != list(range(1, manifest["settings"]["epochs"] + 1)):
        raise ValueError(f"{folder}: incomplete training history")
    if any(not math.isfinite(row["validation"]["macro_f1"]) or not 0 <= row["validation"]["macro_f1"] <= 1 for row in history):
        raise ValueError(f"{folder}: invalid validation score")
    best = max(history, key=lambda row: row["validation"]["macro_f1"])
    if (result["best_epoch"] != best["epoch"] or not math.isclose(
        result["validation_macro_f1"], best["validation"]["macro_f1"], rel_tol=0, abs_tol=1e-12
    )):
        raise ValueError(f"{folder}: checkpoint was not selected by validation macro-F1")
    if not (folder / "best_model/model.pt").is_file():
        raise ValueError(f"{folder}: missing fusion checkpoint")
    with (data_dir / "test.csv").open(encoding="utf-8-sig", newline="") as stream:
        labels = [int(row["label"]) for row in csv.DictReader(stream)]
    if result["test_rows"] != len(labels):
        raise ValueError(f"{folder}: incorrect test row count")
    scores = score_predictions(folder / "predictions.csv", labels, folder / "test_metrics.json", result)
    return {"model": setting, "seed": 42, "best_epoch": best["epoch"],
            "validation_macro_f1": result["validation_macro_f1"], **scores}


def write_matching(path, text, force=False):
    if path.exists():
        if path.read_text(encoding="utf-8") != text and not force:
            raise ValueError(f"Existing output differs: {path}; rerun with --force to overwrite")
    path.write_text(text, encoding="utf-8")


def report_current(output, force=False):
    manifest = read_json(output / "ablation.json")
    if manifest.get("format") != "roberta_large_ablation_seed42_v1":
        raise ValueError("Expected the new RoBERTa-large four-run ablation")
    data_dir = (output / manifest["data_dir"]).resolve()
    splits, hashes = load_splits(data_dir)
    if {split: {"rows": len(splits[split]), "sha256": digest} for split, digest in hashes.items()} != manifest["splits"]:
        raise ValueError("Prepared data changed after training")
    signature = {"csv_sha256": hashes, "auxiliary_sha256": manifest["auxiliary_sha256"]}
    check_cache(output / "features", signature)
    rows = [verify_run(output / setting, manifest, setting, data_dir) for setting in SETTINGS]
    control = rows[0]["accuracy"]
    lines = ["### RoBERTa-large Q+Product ablation (seed 42)", "",
             "| ROBERTA-LARGE | REPORT LABEL | TEST ACCURACY |",
             "|---|---|---:|"]
    reported_names = ("QUESTION + PRODUCT", "WITH_INC", "WITH_SUB", "WITH_INC_SUB")
    for row, label, configuration in zip(rows, LABELS, reported_names):
        row["accuracy_minus_control_pp"] = 100 * (row["accuracy"] - control)
        lines.append(f"| {configuration} | {label} | {row['accuracy']:.2%} |")
    lines.extend(["", "All four runs use the comparison's shared CSVs and the same fusion architecture.",
                  "INC: 1 probability; SUB: 64 hidden features. Disabled inputs are zeroed.",
                  "Each checkpoint is selected by validation macro-F1. One seed; no mean or standard deviation."])
    report = "\n".join(lines) + "\n"
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    write_matching(output / "ablation_results.csv", stream.getvalue(), force)
    write_matching(output / "ablation.md", report, force)
    print(report)
    print("Saved:", output / "ablation.md", flush=True)


def run_current(args):
    import torch
    import transformers

    torch.set_num_threads(4)
    if min(args.epochs, args.batch_size, args.feature_batch_size) < 1:
        raise ValueError("Epochs and batch sizes must be positive")
    comparison_path = args.comparison_root / "comparison.json"
    comparison = read_json(comparison_path)
    if comparison.get("format") not in {"independent_transformer_comparison_v1", "independent_transformer_comparison_v2"}:
        raise ValueError("Expected the comparison manifest from train_transformer_comparison.py")
    data_dir = (args.comparison_root / comparison["data_dir"]).resolve()
    splits, hashes = load_splits(data_dir)
    if hashes != comparison["data"]["csv_sha256"]:
        raise ValueError("Comparison CSVs changed")
    data_log = {split: {"rows": len(records), "sha256": hashes[split]} for split, records in splits.items()}
    if {split: len(records) for split, records in splits.items()} != comparison["data"]["rows"]:
        raise ValueError("Comparison row counts changed")
    if args.prepare_only:
        prepare_auxiliary(args.aux_dir, splits, hashes)
        print("Auxiliary preparation complete. Submit --train on a GPU node.", flush=True)
        return
    model_config = read_json(args.model_path / "config.json")
    if model_config.get("model_type") != "roberta" or not any(
        (args.model_path / name).is_file() for name in ("model.safetensors", "pytorch_model.bin")
    ):
        raise ValueError("Missing or incorrect local pretrained RoBERTa-large checkpoint")
    for filename, digest in comparison["model_sources"]["roberta-large"].get("files_sha256", {}).items():
        check_hash(args.model_path / filename, digest)
    check_prepared(args.aux_dir, hashes)
    if args.check_only:
        print("Shared CSVs and auxiliary preparation checked. Ready for --train.", flush=True)
        return
    make_current_comparison(args.comparison_root)
    from gpu_utils import configure_torch

    # Raises unless CUDA is genuinely usable, and enables TF32 + cuDNN benchmark.
    args.device = configure_torch(args.device, allow_cpu=args.allow_cpu,
                                  allow_tf32=not args.no_tf32)
    paths = {name: train_auxiliary(args.aux_dir, name, args.device) for name in ("inc", "sub")}
    models, saved = load_extractors(paths)
    auxiliary = {name: sha256(path) for name, path in paths.items()}
    settings = {"model": "roberta-large", "input": "qproduct", "seed": 42,
                "epochs": args.epochs, "batch_size": args.batch_size, "max_length": 128,
                "lr": 1e-5, "device": args.device, "precision": args.precision,
                "fixed_padding": True,
                "validation_only": False, "gradient_accumulation_steps": 1,
                "gradient_checkpointing_enabled": False,
                "bf16": args.precision in {"auto", "bf16"} and args.device == "cuda",
                "weight_decay": 0.01, "warmup_ratio": 0.1,
                "torch": torch.__version__, "transformers": transformers.__version__}
    manifest = {"format": "roberta_large_ablation_seed42_v1", "settings": settings,
                "comparison_manifest_sha256": sha256(comparison_path), "splits": data_log,
                "data_dir": os.path.relpath(data_dir, args.output.resolve()), "auxiliary_sha256": auxiliary}
    if args.output.exists() and any(args.output.iterdir()) and not (args.output / "ablation.json").is_file():
        raise ValueError("Existing output has no ablation record; use a new --output")
    args.output.mkdir(parents=True, exist_ok=True)
    write_matching(args.output / "ablation.json", json.dumps(manifest, indent=2) + "\n")
    features = args.output / "features"
    prepare_features(features, splits, data_log, {"csv_sha256": hashes, "auxiliary_sha256": auxiliary},
                     models, saved, args.device, args.feature_batch_size)
    del models, saved
    if args.device == "cuda":
        torch.cuda.empty_cache()
    for setting in SETTINGS:
        folder = args.output / setting
        if folder.exists():
            verify_run(folder, manifest, setting, data_dir)
            print("Reused completed run:", setting, flush=True)
            continue
        command = [sys.executable, str(PROJECT / "src/train_transformer_pytorch.py"),
                   "--data-dir", str(data_dir), "--model", "roberta-large", "--model-path", str(args.model_path),
                   "--input", "qproduct", "--seed", "42", "--epochs", str(args.epochs),
                   "--batch-size", str(args.batch_size), "--max-length", "128", "--lr", "1e-5",
                   "--precision", args.precision, "--fixed-padding",
                   "--gradient-checkpointing", "off",
                   "--device", args.device, "--ablation", setting, "--output", str(folder),
                   "--inc-features", str(features / "inc"), "--sub-features", str(features / "sub"),
                   "--test-features", str(features / "test_aux_features.pt")]
        if args.allow_cpu:
            command.append("--allow_cpu")
        print(f"Training ablation: {setting} | RoBERTa-large Q+Product | seed 42 | lr 1e-5", flush=True)
        subprocess.run(command, env={**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}, check=True)
        verify_run(folder, manifest, setting, data_dir)
    report_current(args.output, force=args.force)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare-only", action="store_true", help="Download public auxiliary data and prepare INC/SUB training inputs")
    mode.add_argument("--train", action="store_true", help="Train INC/SUB, extract features, train four RoBERTa-large runs, and write the table")
    mode.add_argument("--check-only", action="store_true", help="Check prepared data and pretrained RoBERTa files without training")
    parser.add_argument("--comparison-root", type=Path, default=PROJECT / "results/transformer_comparison")
    parser.add_argument("--aux-dir", type=Path, default=PROJECT / "data/ablation_auxiliary")
    parser.add_argument("--model-path", type=Path, default=PROJECT / "saved_models/comparison_pretrained/roberta-large")
    parser.add_argument("--output", type=Path, default=PROJECT / "results/roberta_large_ablation_seed42")
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cuda")
    parser.add_argument("--precision", choices=("auto", "bf16", "fp16", "fp32"), default="auto",
                        help="auto -> bf16 on the H800 Tensor Cores; fp32 for a bit-exact reproduction")
    parser.add_argument("--allow_cpu", action="store_true",
                        help="Permit CPU execution (off by default: refuse silent CPU fallback)")
    parser.add_argument("--no_tf32", action="store_true", help="Disable TF32 matmuls")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--feature-batch-size", type=int, default=256)
    parser.add_argument("--selection", type=Path, help="Historical archive mode only")
    parser.add_argument("--cross-dataset", type=Path, help="Historical archive mode only")
    parser.add_argument("--test-csv", type=Path, help="Historical archive mode only")
    parser.add_argument("--force", action="store_true", help="Overwrite an existing (differing) ablation.md / ablation_results.csv")
    args = parser.parse_args()
    os.environ.update(USE_TF="0", USE_TORCH="1", PYTHONUTF8="1")
    try:
        if args.selection or args.cross_dataset or args.test_csv:
            if args.train or args.check_only or args.prepare_only or not all((args.selection, args.cross_dataset, args.test_csv)):
                parser.error("Historical mode requires --selection, --cross-dataset and --test-csv, without --train/--check-only")
            print(make_ablation(args.selection, args.cross_dataset, args.test_csv))
        elif args.train or args.check_only or args.prepare_only:
            run_current(args)
        else:
            report_current(args.output, force=args.force)
    except (OSError, ValueError, KeyError, TypeError, csv.Error, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Cannot evaluate Transformer ablation: {error}\n")


if __name__ == "__main__":
    main()
