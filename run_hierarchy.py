"""Compare direct QEvasion classification with fine-to-coarse label decoding."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from time import perf_counter

from run_experiment import (
    INPUTS, QE_LABELS, SEED, MiniLM, fit_tfidf, load_corpus, logistic,
    metrics_from_labels, np, ort, pair_features, pd, save_json,
)


BASELINE_MODELS = {
    "tfidf": "tfidf_unigram_bigram",
    "minilm": "minilm_interactions",
}
DECODE = ["direct", "hard", "sum"]
BOOTSTRAP_REPLICATES = 2000
VOTERS = ["annotator1", "annotator2", "annotator3"]


def file_sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def get_hierarchy(train):
    original = pd.read_parquet(INPUTS / "qevasion/train.parquet",
                               columns=["index", "evasion_label"]).set_index("index")
    joint = train.set_index("id")[["label"]].join(original, validate="one_to_one")
    fine_groups = joint.groupby("evasion_label")["label"].unique()
    if joint["evasion_label"].isna().any() or len(fine_groups) != 9:
        raise ValueError("Expected nine fine labels on the filtered training set")
    if any(len(parents) != 1 for parents in fine_groups):
        raise ValueError("Each fine label must map to exactly one coarse label")
    fine_to_coarse = {fine: parents[0] for fine, parents in fine_groups.items()}
    # Match the direct baseline's per-sample weights and equal total weight per parent.
    parent_weights = len(joint) / (len(QE_LABELS) * joint["label"].value_counts())
    fine_weights = {fine: float(parent_weights[parent]) for fine, parent in fine_to_coarse.items()}
    fine_train = train.assign(label=joint["evasion_label"].reindex(train["id"]).to_numpy())
    return fine_train, fine_to_coarse, fine_weights, joint["evasion_label"].value_counts().to_dict()


def old_predictions(baseline, evaluation):
    source_path = baseline / "predictions.csv"
    base = pd.read_csv(source_path)
    base = base.loc[base["task"].eq("QEvasion") & base["model"].isin(BASELINE_MODELS.values())]
    expected_labels = evaluation.set_index("id")["label"]
    output = {}
    for feature, model in BASELINE_MODELS.items():
        data = base.loc[base["model"].eq(model)].set_index("id", verify_integrity=True)
        if set(data.index) != set(expected_labels.index):
            raise ValueError(f"The saved {model} baseline uses a different evaluation split")
        data = data.loc[expected_labels.index]
        if not np.array_equal(data["gold"], expected_labels) or not data["prediction"].isin(QE_LABELS).all():
            raise ValueError(f"The saved {model} baseline uses different label data")
        output[feature] = data["prediction"].to_numpy()
    return output, file_sha256(source_path)


def majority_fine_labels(evaluation, fine_to_coarse):
    original = pd.read_parquet(INPUTS / "qevasion/test.parquet", columns=["index", *VOTERS])
    votes = original.set_index("index").loc[evaluation["id"], VOTERS].reset_index(drop=True)
    counts = np.column_stack([votes.eq(label).sum(axis=1) for label in fine_to_coarse])
    top = counts.argmax(axis=1)
    agreed = counts.max(axis=1) >= 2
    majority = pd.Series(np.asarray(list(fine_to_coarse))[top]).where(agreed)
    if not votes.isin(list(fine_to_coarse)).to_numpy().all():
        raise ValueError("Unexpected annotation in QEvasion test votes")
    return majority, counts, votes


def fit_fine_models(fine_train, evaluation, weights):
    started = perf_counter()
    fine_labels, probabilities, settings = fit_tfidf(fine_train, evaluation, 2, class_weight=weights)
    yield "tfidf", fine_labels, probabilities, dict(settings, fit_seconds=perf_counter() - started)

    encoder = MiniLM()
    started = perf_counter()
    train_pair, eval_pair, text_count = encoder.encode_pairs(fine_train, evaluation, "QEvasion")
    encoding_seconds = perf_counter() - started
    started = perf_counter()
    features = pair_features(train_pair, interactions=True)
    model = logistic(weights).fit(features, fine_train["label"])
    predictions = model.predict_proba(pair_features(eval_pair, interactions=True))
    yield "minilm", model.classes_.tolist(), predictions, {
        "features": features.shape[1], "iterations": int(model.n_iter_.max()),
        "fit_seconds": perf_counter() - started,
        "encoding_seconds": encoding_seconds, "unique_texts": text_count,
    }


def decode_fine(probabilities, labels, fine_to_coarse):
    parents = np.asarray([fine_to_coarse[label] for label in labels])
    winning_fine = np.argmax(probabilities, axis=1)
    sums = np.column_stack([probabilities[:, parents == parent].sum(axis=1) for parent in QE_LABELS])
    if not np.isfinite(sums).all() or not np.allclose(sums.sum(axis=1), 1.0):
        raise ValueError("Fine-to-coarse probabilities must sum to one")
    return np.asarray(labels)[winning_fine], parents[winning_fine], np.asarray(QE_LABELS)[sums.argmax(axis=1)], sums


def interview_resamples(groups):
    group_codes, interviews = pd.factorize(groups, sort=True)
    generator = np.random.default_rng(SEED)
    multiplicity = generator.multinomial(
        len(interviews), np.full(len(interviews), 1 / len(interviews)), BOOTSTRAP_REPLICATES
    )
    return group_codes, multiplicity


def bootstrap_f1(gold, predicted, group_codes, multiplicity):
    gold_ids = pd.Categorical(gold, categories=QE_LABELS).codes
    prediction_ids = pd.Categorical(predicted, categories=QE_LABELS).codes
    size = len(QE_LABELS)
    by_group = np.zeros((multiplicity.shape[1], size, size), dtype=int)
    np.add.at(by_group, (group_codes, gold_ids, prediction_ids), 1)
    matrices = np.einsum("rg,gij->rij", multiplicity, by_group)
    diagonal = np.diagonal(matrices, axis1=1, axis2=2)
    counts = matrices.sum(axis=1) + matrices.sum(axis=2)
    return np.divide(2 * diagonal, counts, out=np.zeros_like(diagonal, dtype=float),
                     where=counts > 0).mean(axis=1)


def changes(gold, old, new):
    wrong, right = np.asarray(old) != gold, np.asarray(new) == gold
    return {"fixed": int((wrong & right).sum()), "new_errors": int((~wrong & ~right).sum()),
            "changed_label": int((old != new).sum())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=Path("results/run1"))
    parser.add_argument("--output", required=True, type=Path, help="New result directory")
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    random.seed(SEED)
    np.random.seed(SEED)
    ort.set_seed(SEED)
    manifest = json.loads((INPUTS / "manifest.json").read_text())
    inputs = {name: details for name, details in manifest.items() if not name.startswith("qnli/")}
    if any(file_sha256(INPUTS / name) != details["sha256"] for name, details in inputs.items()):
        raise ValueError("Input checksum differs from the download manifest")

    with TemporaryDirectory(prefix="qevasion-hierarchy-") as cache:
        train, evaluation, stats = load_corpus("qevasion", "test", cache)
    reference = json.loads((args.baseline / "data_stats.json").read_text())["QEvasion"]
    if stats != reference:
        raise ValueError("The filtered source corpus differs from the saved experiment")
    fine_train, hierarchy, weights, fine_counts = get_hierarchy(train)
    direct, baseline_sha = old_predictions(args.baseline, evaluation)
    fine_gold, vote_counts, votes = majority_fine_labels(evaluation, hierarchy)
    agreed = fine_gold.notna().to_numpy()
    gold = evaluation["label"].to_numpy()
    groups, multiplicity = interview_resamples(evaluation["group"])
    annotations = {
        "fine_vote_majority_rows": int(agreed.sum()),
        "fine_vote_unanimous_rows": int((vote_counts.max(axis=1) == len(VOTERS)).sum()),
        "fine_vote_majority_parent_matches_official_gold": int((fine_gold.map(hierarchy) == gold).sum()),
        "fine_vote_counts": fine_gold.value_counts().to_dict(),
    }

    metrics, rows, analysis, settings = [], [], {}, {}
    for feature, fine_labels, probabilities, config in fit_fine_models(fine_train, evaluation, weights):
        fine, hard, soft, sums = decode_fine(probabilities, fine_labels, hierarchy)
        outputs = dict(zip(DECODE, (direct[feature], hard, soft)))
        direct_f1 = metrics_from_labels(gold, direct[feature], QE_LABELS)["macro_f1"]
        direct_bootstrap = bootstrap_f1(gold, outputs["direct"], groups, multiplicity)
        changes_by_method = {}
        for decoder, prediction in outputs.items():
            score = metrics_from_labels(gold, prediction, QE_LABELS)
            metrics.append({"feature": feature, "decoder": decoder, **score})
            if decoder != "direct":
                distribution = bootstrap_f1(gold, prediction, groups, multiplicity) - direct_bootstrap
                changes_by_method[decoder] = {
                    **changes(gold, outputs["direct"], prediction),
                    "delta_macro_f1": score["macro_f1"] - direct_f1,
                    "paired_95_percentile_ci": np.quantile(distribution, [.025, .975]).tolist(),
                }
            print(f"{feature:7s} {decoder:6s}: accuracy={score['accuracy']:.4f} "
                  f"macro_f1={score['macro_f1']:.4f}", flush=True)
        analysis[feature] = {
            "fine_vote_majority_evaluation": metrics_from_labels(fine_gold[agreed], fine[agreed], fine_labels),
            "changes_vs_direct": changes_by_method,
            "hard_soft_agree": int((hard == soft).sum()),
            "sum_differs_from_leaf_parent": int((hard != soft).sum()),
            "decoded_counts": {k: pd.Series(v).value_counts().to_dict() for k, v in outputs.items()},
        }
        settings[feature] = config
        rows.append(pd.DataFrame({
            "feature": feature, "id": evaluation["id"], "coarse_gold": gold,
            "fine_vote_majority": fine_gold, **{voter: votes[voter] for voter in VOTERS},
            "fine_prediction": fine, **{f"coarse_{key}": pred for key, pred in outputs.items()},
            **{f"sum_p_{label}": sums[:, i] for i, label in enumerate(QE_LABELS)},
            **{f"fine_p_{label}": probabilities[:, i] for i, label in enumerate(fine_labels)},
        }))
    pd.DataFrame(metrics)[["feature", "decoder", "accuracy", "macro_f1", "macro_precision",
                           "macro_recall"]].to_csv(out / "metrics.csv", index=False)
    pd.concat(rows, ignore_index=True).to_csv(out / "predictions.csv", index=False, float_format="%.10g")
    save_json(out / "metrics.json", metrics)
    save_json(out / "analysis.json", {
        "train_rows": len(train), "test_rows": len(evaluation), "test_interviews": len(set(groups)),
        "train_fine_counts": fine_counts, "fine_to_coarse": hierarchy, "annotations": annotations,
        "features": analysis,
    })
    save_json(out / "config.json", {
        "seed": SEED, "parent_matched_fine_weights": weights, "inputs": inputs,
        "baseline_models": BASELINE_MODELS, "baseline_predictions_sha256": baseline_sha,
        "baseline_config_sha256": file_sha256(args.baseline / "config.json"),
        "cluster_bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "models": settings, "seconds": perf_counter() - started,
    })


if __name__ == "__main__":
    main()
