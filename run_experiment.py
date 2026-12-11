"""Run the QEvasion and QNLI experiment with frozen MiniLM features on a CPU."""

import argparse
from collections import Counter
from datetime import datetime
from hashlib import file_digest
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import random
import resource
import sys
from time import perf_counter
from urllib.parse import urlsplit, urlunsplit

WORKSPACE = Path(__file__).resolve().parent
INPUTS = WORKSPACE / "inputs"
SEED = 42
THREADS = 4
BATCH_SIZE = 64
MAX_TOKENS = 192
MAX_FEATURES = 60_000
QE_LABELS = ["Clear Reply", "Ambivalent Reply", "Clear Non-Reply"]
QNLI_LABELS = ["Contains answer", "Does not contain answer"]
QE_MAP = dict(zip(["Clear Reply", "Ambivalent", "Clear Non-Reply"], QE_LABELS))
QNLI_MAP = dict(enumerate(QNLI_LABELS))

os.environ["OMP_NUM_THREADS"] = str(THREADS)
os.environ["OPENBLAS_NUM_THREADS"] = str(THREADS)
os.environ["MKL_NUM_THREADS"] = str(THREADS)
os.environ["RAYON_NUM_THREADS"] = str(THREADS)
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
import onnxruntime as ort
import pandas as pd
from datasets import load_dataset
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from tokenizers import Tokenizer


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def text_column(series):
    return series.astype("string").str.replace(r"\s+", " ", regex=True).str.strip()


def interview_group(url):
    parts = urlsplit(url.strip())
    return urlunsplit(("", parts.netloc.casefold(), parts.path.rstrip("/"), "", ""))


def adapt(raw, corpus):
    if corpus == "qevasion":
        columns = {"question": "text_a", "interview_answer": "text_b", "index": "id"}
        labels = raw["clarity_label"].map(QE_MAP)
        groups = raw["url"].map(interview_group)
    else:
        columns = {"question": "text_a", "sentence": "text_b", "idx": "id"}
        labels = raw["label"].map(QNLI_MAP)
        groups = text_column(raw["question"]).str.casefold()
    if labels.isna().any():
        raise ValueError(f"Unexpected label in {corpus}")
    adapted = raw[list(columns)].rename(columns=columns)
    return adapted.assign(
        text_a=text_column(adapted["text_a"]),
        text_b=text_column(adapted["text_b"]),
        label=labels,
        group=groups,
    )


def load_corpus(corpus, eval_split, cache_dir):
    splits = {"train": "train", "eval": eval_split}
    raw = load_dataset(
        "parquet",
        data_files={key: str(INPUTS / corpus / f"{name}.parquet") for key, name in splits.items()},
        cache_dir=str(cache_dir),
    )
    raw = {key: data.to_pandas() for key, data in raw.items()}
    frames = {key: adapt(data, corpus) for key, data in raw.items()}
    stats = {}
    for key, frame in frames.items():
        missing = frame[["text_a", "text_b", "label"]].isna().any(axis=1)
        empty = frame[["text_a", "text_b"]].eq("").any(axis=1)
        stats[key] = {
            "source_split": splits[key],
            "raw_rows": len(frame),
            "raw_field_types": {col: str(dtype) for col, dtype in raw[key].dtypes.items()},
            "raw_field_missing": {
                col: int(raw[key][col].isna().sum() + raw[key][col].eq("").sum())
                for col in raw[key]
            },
            "missing_core": int(missing.sum()),
            "empty_core": int(empty.sum()),
            "duplicate_pairs": int(frame.duplicated(["text_a", "text_b"]).sum()),
            "duplicate_pairs_same_label": int(frame.duplicated(["text_a", "text_b", "label"]).sum()),
            "groups": frame["group"].nunique(),
        }
        frames[key] = frame.loc[~(missing | empty)].copy()

    train, eval_data = frames.values()
    group_overlap = set(train["group"]) & set(eval_data["group"])
    same_group = train["group"].isin(group_overlap)
    # A response copied under a separate URL also reveals test material.
    if corpus == "qevasion":
        same_answer = train["text_b"].str.casefold().isin(eval_data["text_b"].str.casefold())
    else:
        same_answer = pd.Series(False, index=train.index)
    train = train.loc[~(same_group | same_answer)].reset_index(drop=True)
    eval_data = eval_data.reset_index(drop=True)
    assert not set(train["group"]) & set(eval_data["group"])
    if corpus == "qevasion":
        assert not set(train["text_b"].str.casefold()) & set(eval_data["text_b"].str.casefold())
    stats.update({
        "overlapping_groups": len(group_overlap),
        "removed_same_group": int(same_group.sum()),
        "removed_same_answer_other_group": int((same_answer & ~same_group).sum()),
        "labels_before_filtering": {
            key: frame["label"].value_counts().to_dict() for key, frame in frames.items()
        },
    })
    for key, frame in (("train", train), ("eval", eval_data)):
        stats[key].update({
            "used_rows": len(frame),
            "used_groups": frame["group"].nunique(),
            "label_counts": frame["label"].value_counts().to_dict(),
            "majority_fractions": frame["label"].value_counts(normalize=True).to_dict(),
            "word_lengths": {
                col: frame[col].str.split().str.len().astype(float).describe(percentiles=[.5, .95]).to_dict()
                for col in ("text_a", "text_b")
            },
        })
    if corpus == "qevasion":
        original = frames["train"].assign(president=raw["train"]["president"])
        group_presidents = original.groupby("group")["president"].agg(
            lambda names: names.iloc[0] if names.nunique(dropna=False) == 1 else "Unknown"
        )
        evasion_by_id = raw["train"].set_index("index")["evasion_label"]
        stats["train_evasion"] = evasion_by_id.loc[train["id"]].value_counts().to_dict()
        test_votes = raw["eval"][["annotator1", "annotator2", "annotator3"]].stack()
        stats["eval_evasion_votes"] = test_votes[test_votes.ne("")].value_counts().to_dict()
        for frame in (train, eval_data):
            frame["president"] = frame["group"].map(group_presidents).fillna("Unknown")
        stats["train_president"] = train["president"].value_counts().to_dict()
        stats["eval_president"] = eval_data["president"].value_counts().to_dict()
    return train, eval_data, stats


class MiniLM:
    def __init__(self):
        self.tokenizer = Tokenizer.from_file(str(INPUTS / "minilm/tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=MAX_TOKENS)
        self.tokenizer.no_padding()
        options = ort.SessionOptions()
        options.intra_op_num_threads = THREADS
        options.inter_op_num_threads = 1
        options.use_deterministic_compute = True
        self.session = ort.InferenceSession(
            str(INPUTS / "minilm/model.onnx"), options, providers=["CPUExecutionProvider"]
        )
        self.pad_id = self.tokenizer.token_to_id("[PAD]")

    def encode(self, texts, name):
        embeddings = np.empty((len(texts), 384), dtype=np.float32)
        chunk_size = 4096
        start = perf_counter()
        for offset in range(0, len(texts), chunk_size):
            tokenized = self.tokenizer.encode_batch(texts[offset:offset + chunk_size].tolist())
            order = sorted(range(len(tokenized)), key=lambda index: len(tokenized[index]))
            for cursor in range(0, len(order), BATCH_SIZE):
                indices = order[cursor:cursor + BATCH_SIZE]
                batch = [tokenized[index] for index in indices]
                ids = np.full((len(batch), len(batch[-1])), self.pad_id, dtype=np.int64)
                attention = np.zeros_like(ids)
                for row, tokens in enumerate(batch):
                    width = len(tokens)
                    ids[row, :width] = tokens.ids
                    attention[row, :width] = 1
                hidden, = self.session.run(None, {
                    "input_ids": ids,
                    "attention_mask": attention,
                    "token_type_ids": np.zeros_like(ids),
                })
                mask = attention.astype(np.float32)
                vectors = np.einsum("btd,bt->bd", hidden, mask) / mask.sum(axis=1, keepdims=True)
                norms = np.linalg.norm(vectors, axis=1, keepdims=True)
                embeddings[offset + np.array(indices)] = vectors / np.maximum(norms, 1e-12)
            if offset % (chunk_size * 4) == 0 or offset + len(tokenized) == len(texts):
                print(f"  {name}: {offset + len(tokenized):,}/{len(texts):,} texts, "
                      f"{perf_counter() - start:.1f} s", flush=True)
        return embeddings

    def encode_pairs(self, train, evaluation, corpus):
        lengths = [len(train), len(evaluation)]
        columns = pd.concat([train["text_a"], evaluation["text_a"], train["text_b"],
                             evaluation["text_b"]], ignore_index=True)
        indices, unique = pd.factorize(columns, sort=False)
        vectors = self.encode(np.asarray(unique), corpus)
        a_train, a_eval, b_train, b_eval = np.split(indices, np.cumsum(lengths + lengths)[:-1])
        return (vectors[a_train], vectors[b_train]), (vectors[a_eval], vectors[b_eval]), len(unique)


def pair_features(pair, interactions=False):
    a, b = pair
    if interactions:
        return np.concatenate((a, b, np.abs(a - b), a * b), axis=1)
    return np.concatenate((a, b), axis=1)


def text_pairs(frame):
    return frame["text_a"] + " __pair_sep__ " + frame["text_b"]


def logistic(class_weight="balanced"):
    return LogisticRegression(C=1.0, solver="lbfgs", max_iter=400, tol=1e-4,
                              class_weight=class_weight, random_state=SEED)


def fit_tfidf(train, evaluation, max_ngram, class_weight="balanced"):
    vectorizer = TfidfVectorizer(ngram_range=(1, max_ngram), min_df=2, sublinear_tf=True,
                                max_features=MAX_FEATURES, dtype=np.float32)
    features = vectorizer.fit_transform(text_pairs(train))
    model = logistic(class_weight).fit(features, train["label"])
    probabilities = model.predict_proba(vectorizer.transform(text_pairs(evaluation)))
    return model.classes_.tolist(), probabilities, {"features": len(vectorizer.vocabulary_),
                                                     "iterations": int(model.n_iter_.max())}


def metrics_from_labels(gold, pred, labels):
    p, r, f, n = precision_recall_fscore_support(gold, pred, labels=labels, zero_division=0)
    return {
        "accuracy": float(accuracy_score(gold, pred)),
        "macro_precision": float(p.mean()),
        "macro_recall": float(r.mean()),
        "macro_f1": float(f.mean()),
        "classes": {
            label: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]),
                    "support": int(n[i])}
            for i, label in enumerate(labels)
        },
        "confusion_matrix": confusion_matrix(gold, pred, labels=labels).tolist(),
    }


class Results:
    def __init__(self):
        self.metrics = []
        self.predictions = []

    def add(self, task, name, frame, labels, model_labels, probabilities, **settings):
        probs = probabilities[:, [model_labels.index(label) for label in labels]]
        if not np.isfinite(probs).all() or not np.allclose(probs.sum(axis=1), 1.0):
            raise ValueError(f"Invalid probabilities for {task}/{name}")
        predicted = np.asarray(labels)[probs.argmax(axis=1)]
        scores = {"task": task, "model": name, **metrics_from_labels(frame["label"], predicted, labels),
                  **settings}
        self.metrics.append(scores)
        self.predictions.append(pd.DataFrame({
            "task": task, "model": name, "id": frame["id"], "gold": frame["label"],
            "prediction": predicted,
            **{f"p_{label.lower().replace(' ', '_').replace('-', '_')}": probs[:, i]
               for i, label in enumerate(labels)},
        }))
        print(f"{task:8s} {name:23s} accuracy={scores['accuracy']:.4f} "
              f"macro_f1={scores['macro_f1']:.4f}", flush=True)
        return predicted


def plot_distributions(out, train, evaluation, stats):
    figure, axes = plt.subplots(1, 2, figsize=(9, 3.7), layout="constrained")
    for axis, items, labels, title in (
        (axes[0], [stats["train"]["label_counts"], stats["eval"]["label_counts"]],
         QE_LABELS, "Clarity labels"),
        (axes[1], [stats["train_evasion"], stats["eval_evasion_votes"]],
         list(stats["train_evasion"]), "Evasion categories"),
    ):
        positions = np.arange(len(labels))
        for shift, counts, split, color in zip((-.2, .2), items, ("Train", "Test"), ("#245a81", "#2c8a75")):
            axis.bar(positions + shift, [100 * counts.get(k, 0) / sum(counts.values()) for k in labels],
                     width=.38, label=split if axis is axes[0] or split == "Train" else "Test annotator votes",
                     color=color)
        axis.set_xticks(positions, labels, rotation=48, ha="right", fontsize=8)
        axis.set_ylabel("Share (%)")
        axis.set_title(title)
        axis.legend(frameon=False, fontsize=8)
    figure.savefig(out / "label_distributions.png", dpi=180)
    plt.close(figure)
    figure, axes = plt.subplots(1, 2, figsize=(9, 3.7), layout="constrained")
    data = pd.concat([train, evaluation], ignore_index=True)
    for axis, col, title in zip(axes, ("text_a", "text_b"), ("Question length", "Answer length")):
        lengths = data[col].str.split().str.len().clip(lower=1)
        axis.boxplot([lengths[data["label"].eq(label)] for label in QE_LABELS], orientation="horizontal",
                     tick_labels=["Clear", "Ambivalent", "Non-reply"], showfliers=True,
                     flierprops={"markersize": 2, "alpha": .25})
        axis.set_xscale("log")
        axis.set_title(title)
        axis.set_xlabel("Whitespace-delimited words (log scale)")
    figure.savefig(out / "length_distributions.png", dpi=180)
    plt.close(figure)


def plot_confusion(out, scores, labels):
    figure, axis = plt.subplots(figsize=(5, 4), layout="constrained")
    matrix = np.asarray(scores["confusion_matrix"])
    axis.imshow(matrix, cmap="Blues", vmin=0)
    for (i, j), value in np.ndenumerate(matrix):
        axis.text(j, i, str(value), ha="center", va="center",
                  color="white" if value > matrix.max() / 2 else "#122338")
    axis.set_xticks(range(len(labels)), labels, rotation=20, ha="right", fontsize=8)
    axis.set_yticks(range(len(labels)), labels, fontsize=8)
    axis.set(xlabel="Predicted", ylabel="Gold", title=scores["model"])
    figure.savefig(out / "confusion_matrix.png", dpi=180)
    plt.close(figure)


def add_majority(results, corpus, train, evaluation, labels):
    features = np.zeros((len(train), 1))
    model = DummyClassifier(strategy="most_frequent").fit(features, train["label"])
    predictions = model.predict_proba(np.zeros((len(evaluation), 1)))
    results.add(corpus, "majority", evaluation, labels, model.classes_.tolist(), predictions)


def qevasion_models(results, encoder, train, evaluation):
    add_majority(results, "QEvasion", train, evaluation, QE_LABELS)
    for ngram, name in ((1, "tfidf_unigram"), (2, "tfidf_unigram_bigram")):
        started = perf_counter()
        classes, probability, settings = fit_tfidf(train, evaluation, ngram)
        results.add("QEvasion", name, evaluation, QE_LABELS, classes, probability,
                    seconds=perf_counter() - started, **settings)
    started = perf_counter()
    train_pair, eval_pair, texts = encoder.encode_pairs(train, evaluation, "QEvasion")
    encoding = {"seconds": perf_counter() - started, "unique_texts": texts}
    for interactions, name in ((False, "minilm_concat"), (True, "minilm_interactions")):
        started = perf_counter()
        features = pair_features(train_pair, interactions)
        model = logistic().fit(features, train["label"])
        probabilities = model.predict_proba(pair_features(eval_pair, interactions))
        results.add("QEvasion", name, evaluation, QE_LABELS, model.classes_.tolist(), probabilities,
                    features=features.shape[1], iterations=int(model.n_iter_.max()),
                    seconds=perf_counter() - started)
    return model, encoding


def qnli_models(results, encoder, source_model, train, evaluation):
    add_majority(results, "QNLI", train, evaluation, QNLI_LABELS)
    started = perf_counter()
    classes, probability, settings = fit_tfidf(train, evaluation, 2)
    results.add("QNLI", "tfidf_target", evaluation, QNLI_LABELS, classes, probability,
                seconds=perf_counter() - started, **settings)
    started = perf_counter()
    train_pair, eval_pair, texts = encoder.encode_pairs(train, evaluation, "QNLI")
    encoding = {"seconds": perf_counter() - started, "unique_texts": texts}
    started = perf_counter()
    eval_features = pair_features(eval_pair, interactions=True)
    source_probs = source_model.predict_proba(eval_features)
    clear = source_model.classes_.tolist().index("Clear Reply")
    transfer_probs = np.column_stack((source_probs[:, clear], 1 - source_probs[:, clear]))
    results.add("QNLI", "minilm_direct_transfer", evaluation, QNLI_LABELS, QNLI_LABELS, transfer_probs,
                seconds=perf_counter() - started)
    started = perf_counter()
    train_features = pair_features(train_pair, interactions=True)
    model = logistic().fit(train_features, train["label"])
    results.add("QNLI", "minilm_adapted", evaluation, QNLI_LABELS, model.classes_.tolist(),
                model.predict_proba(eval_features), features=train_features.shape[1],
                iterations=int(model.n_iter_.max()), seconds=perf_counter() - started)
    return encoding


def diagnose(out, results, train, evaluation):
    qe_scores = [item for item in results.metrics if item["task"] == "QEvasion"]
    best = max(qe_scores, key=lambda item: item["macro_f1"])
    plot_confusion(out, best, QE_LABELS)
    predictions = pd.concat(results.predictions, ignore_index=True)
    best_predictions = predictions.loc[
        predictions["task"].eq("QEvasion") & predictions["model"].eq(best["model"]),
        ["id", "prediction"],
    ]
    examples = evaluation.merge(best_predictions, on="id", validate="one_to_one")
    n_words = examples["text_b"].str.split().str.len()
    cutoff = float(train["text_b"].str.split().str.len().median())
    groups = examples.assign(length_band=np.where(n_words > cutoff, "long", "short"))
    by_group = {}
    for name in ("president", "length_band"):
        by_group[name] = {
            key: dict(count=len(part), **metrics_from_labels(part["label"], part["prediction"], QE_LABELS))
            for key, part in groups.groupby(name)
        }
    errors = examples.loc[examples["label"].ne(examples["prediction"]),
                          ["id", "group", "label", "prediction", "president"]]
    errors.to_csv(out / "errors.csv", index=False)
    save_json(out / "analysis.json", {
        "best_qevasion_model": best["model"],
        "training_answer_median_words": cutoff,
        "groups": by_group,
    })
    numeric = ["task", "model", "accuracy", "macro_precision", "macro_recall", "macro_f1"]
    pd.DataFrame(results.metrics)[numeric].to_csv(out / "metrics.csv", index=False)
    predictions.to_csv(out / "predictions.csv", index=False, float_format="%.10g")
    save_json(out / "metrics.json", results.metrics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="New run output directory")
    options = parser.parse_args()
    out = options.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    start_time = datetime.now().astimezone().isoformat(timespec="seconds")
    manifest = json.loads((INPUTS / "manifest.json").read_text())
    for name, info in manifest.items():
        with (INPUTS / name).open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != info["sha256"]:
                raise ValueError(f"Checksum mismatch for {name}")
    random.seed(SEED)
    np.random.seed(SEED)
    ort.set_seed(SEED)
    cpu_info = Path("/proc/cpuinfo").read_text().splitlines()
    cpu = next(line.split(":", 1)[1].strip() for line in cpu_info if line.startswith("model name"))
    packages = ["datasets", "numpy", "pandas", "pyarrow", "scikit-learn", "onnxruntime",
                "tokenizers", "matplotlib"]
    config = {
        "seed": SEED, "cpu": cpu, "threads": THREADS, "platform": platform.platform(),
        "python": sys.version.split()[0], "packages": {name: version(name) for name in packages},
        "device": "CPUExecutionProvider", "encoder": "all-MiniLM-L6-v2 / INT8 AVX512 VNNI",
        "encoder_batch_size": BATCH_SIZE, "encoder_max_tokens": MAX_TOKENS,
        "preprocessing": {"whitespace": "strip and collapse", "case": "model tokenizers lowercase",
                          "truncation": "keep prefix and special tokens", "pooling": "masked mean + L2"},
        "lr": {"solver": "lbfgs", "C": 1, "max_iter": 400, "tol": 1e-4, "class_weight": "balanced",
               "learning_rate": None, "early_stopping": None},
        "tfidf": {"ngrams": [[1, 1], [1, 2]], "min_df": 2, "max_features": MAX_FEATURES,
                  "sublinear_tf": True, "delimiter": "__pair_sep__"},
        "direct_label_map": {"Clear Reply": QNLI_LABELS[0], "Ambivalent Reply": QNLI_LABELS[1],
                             "Clear Non-Reply": QNLI_LABELS[1]},
        "qevasion_label_map": QE_MAP, "qnli_label_map": QNLI_MAP,
        "inputs": manifest, "start_time": start_time,
    }
    save_json(out / "config.json", config)
    print(f"CPU: {cpu} | {THREADS} threads | seed {SEED}", flush=True)
    qe_train, qe_eval, qe_stats = load_corpus("qevasion", "test", out / "dataset_cache")
    qnli_train, qnli_eval, qnli_stats = load_corpus("qnli", "validation", out / "dataset_cache")
    print(f"QEvasion: train={len(qe_train)} test={len(qe_eval)} removed={qe_stats['removed_same_group']} "
          f"+{qe_stats['removed_same_answer_other_group']}; QNLI: train={len(qnli_train)} "
          f"evaluation={len(qnli_eval)}", flush=True)
    save_json(out / "data_stats.json", {"QEvasion": qe_stats, "QNLI": qnli_stats})
    plot_distributions(out, qe_train, qe_eval, qe_stats)
    encoder = MiniLM()
    results = Results()
    source_model, qe_encoding = qevasion_models(results, encoder, qe_train, qe_eval)
    qnli_encoding = qnli_models(results, encoder, source_model, qnli_train, qnli_eval)
    diagnose(out, results, qe_train, qe_eval)
    timing = {"QEvasion_encoding": qe_encoding, "QNLI_encoding": qnli_encoding,
              "total_seconds": perf_counter() - started,
              "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024}
    save_json(out / "runtime.json", timing)
    print(f"Complete: {timing['total_seconds']:.1f} s, peak RSS {timing['peak_rss_mib']:.0f} MiB", flush=True)


if __name__ == "__main__":
    main()
