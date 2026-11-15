import argparse
import json
import pickle

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score

import config as C
from dataset import (
    ENCODERS,
    EVAL_PARENTS,
    head_dir_path,
    head_manifest_path,
    load_eval_features,
    load_train_features,
)

# Metadata
BALANCE_SCHEMES = ("none", "balanced", "sqrt_balanced")
AUGMENTATIONS = ("none", "reference", "sam")

# Configuration
REGULARIZATION = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)
WIDENED_REGULARIZATION = (1e-6, 1e-5, 10.0, 100.0, 1000.0)
JTT_LAMBDA_UP = 10.0

PROBE_MAX_ITER = 2000
PROBE_SOLVER = "lbfgs"
PROBE_RANDOM_STATE = 202

DELTA = 0.01
MIN_ACC_SPREAD = 0.10
MIN_NEAR_BEST = 3

def class_weights(y, scheme):
    if scheme == "none":
        return None

    # Estimate inverse-frequency weights from the current training labels
    values, counts = np.unique(y, return_counts=True)
    weights = {int(label): len(y) / (len(values) * count)
               for label, count in zip(values, counts)}

    if scheme == "sqrt_balanced":
        weights = {label: float(np.sqrt(weight)) for label, weight in weights.items()}

    return weights

# Evaluation metrics
def group_metrics(y_true, predictions, img_ids):
    # Join predictions with the fixed evaluation-group assignments
    groups = pd.read_csv(C.SPLITS_DIR / "groups_EVAL_ONLY.csv")[
        ["img_id", "group"]
    ]
    frame = pd.DataFrame({"img_id": img_ids, "y": y_true, "prediction": predictions})
    frame = frame.merge(groups, on="img_id", how="left", validate="one_to_one")

    if frame.group.isna().any():
        raise ValueError("evaluation features contain unknown img_ids")

    return {
        str(int(group)): float(accuracy_score(rows.y, rows.prediction))
        for group, rows in frame.groupby("group", sort=True)
    }

def evaluate(model, features, include_group_metrics=False):
    # Generate predictions once and reuse them for all classification metrics
    y_true = features["y"].astype(int)
    predictions = model.predict(features["probe_features"])

    metrics = {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, predictions)),
        "positive_rate": float(y_true.mean()),
    }

    if include_group_metrics:
        groups = group_metrics(y_true, predictions, features["img_ids"])
        metrics["group_accuracy"] = groups
        metrics["wga"] = min(groups.values())

    if len(np.unique(y_true)) == 2:
        metrics["roc_auc"] = float(
            roc_auc_score(y_true, model.predict_proba(features["probe_features"])[:, 1])
        )
    return metrics

# Model fitting and candidate evaluation
def fit_model(x_train, y_train, regularization, balance, sample_weight=None):
    # Convert the regularization grid value to sklearn's inverse-C parameter
    model = LogisticRegression(
        C=1.0 / regularization,
        class_weight=class_weights(y_train, balance),
        max_iter=PROBE_MAX_ITER,
        solver=PROBE_SOLVER,
        random_state=PROBE_RANDOM_STATE,
    )

    model.fit(x_train, y_train, sample_weight=sample_weight)
    return model

def evaluate_candidate(x_train, y_train, regularization, balance,
                       eval_features, sample_weight=None):
    # Fit one candidate, then evaluate it consistently on every split
    model = fit_model(x_train, y_train, regularization, balance, sample_weight)

    metrics = {
        name: evaluate(
            model,
            features,
            include_group_metrics=name.startswith("test_")
        )
        for name, features in eval_features.items()
    }
    return model, metrics

# Candidate pool construction
def add_candidate(candidates, pool, augmentation, balance,
                  regularization, representation, model, metrics):
    # Keep candidate metadata and its evaluation metrics together
    candidate = {
        "pool": pool,
        "augmentation": augmentation,
        "balance": balance,
        "regularization": regularization,
        "representation": representation,
        "model": model,
        "metrics": metrics,
    }

    candidates.append(candidate)

def jtt_sample_weights(x_train, y_train, regularization, balance, lambda_up):
    # Train an unweighted base model to identify examples JTT should emphasize
    base_model = fit_model(x_train, y_train, regularization, balance)
    errors = base_model.predict(x_train) != y_train

    weights = np.ones(len(y_train), dtype=np.float64)
    weights[errors] *= lambda_up
    return weights

def add_candidates(pool, encoder, augmentations, balances, regularizations,
                   representation, eval_features, candidates,
                   sample_weight_factory=None):
    # Enumerate the fixed grid and reuse the same fit/evaluate path for each row
    for augmentation in augmentations:
        x_train, y_train = load_train_features(encoder, augmentation, representation)

        for balance in balances:
            for regularization in regularizations:
                sample_weight = None

                if sample_weight_factory is not None:
                    # JTT supplies weights based on errors from a base model
                    sample_weight = sample_weight_factory(
                        x_train, y_train, regularization, balance
                    )

                model, metrics = evaluate_candidate(
                    x_train, y_train, regularization, balance, eval_features,
                    sample_weight
                )
                add_candidate(
                    candidates, pool, augmentation, balance,
                    regularization, representation, model, metrics
                )

def diversity_summary(candidates, delta):
    # Measure WGA diversity on the held-out design split
    wga_values = [
        row["metrics"]["test_D"]["wga"]
        for row in candidates
    ]

    summary = {
        "F_e": len(candidates),
        "test_D_wga_min": min(wga_values),
        "test_D_wga_max": max(wga_values),
        "test_D_wga_range": max(wga_values) - min(wga_values),
    }

    # Count candidates close to the best validation balanced accuracy
    for validation in ("val_bal", "val_sp"):
        best = max(row["metrics"][validation]["balanced_accuracy"] for row in candidates)
        summary[f"best_{validation}_acc_bal"] = best
        summary[f"F_delta_{validation}"] = sum(
            best - row["metrics"][validation]["balanced_accuracy"] <= delta
            for row in candidates
        )

    # Count candidates close to the best design-split WGA
    best = max(wga_values)
    summary["best_test_D_wga"] = best
    summary["F_delta_test_D"] = sum(
        best - value <= delta
        for value in wga_values
    )
    return summary

def gate_passes(summary, min_acc_spread, min_near_best):
    # Continue widening until design-split WGA diversity and coverage are adequate
    return (
        summary["test_D_wga_range"] >= min_acc_spread
        and summary["F_delta_test_D"] >= min_near_best
    )

# Staged pool expansion
def run_candidate_stages(encoder, eval_features):
    # Keep all candidates from stages evaluated before the gate passes
    candidates = []
    stages = []

    def record_stage(name, stage_candidates):
        summary = diversity_summary(stage_candidates, DELTA)
        summary["widening_step"] = name
        summary["gate_passed"] = gate_passes(
            summary, MIN_ACC_SPREAD, MIN_NEAR_BEST
        )
        stages.append(summary)

    # Each tuple describes one final-feature widening step.
    stages_to_run = [
        ("initial", REGULARIZATION, "final", eval_features),
        ("W1", WIDENED_REGULARIZATION, "final", eval_features),
        ("W2", REGULARIZATION, "final", eval_features),
    ]

    for name, regularizations, representation, stage_eval in stages_to_run:
        previous_count = len(candidates)
        add_candidates(
            name, encoder, AUGMENTATIONS, BALANCE_SCHEMES, regularizations,
            representation, stage_eval, candidates,
            (lambda x, y, regularization, balance: jtt_sample_weights(
                x, y, regularization, balance, JTT_LAMBDA_UP
            )) if name == "W2" else None,
        )
        record_stage(name, candidates[previous_count:])

        if stages[-1]["gate_passed"]:
            break
    else:
        # Load intermediate features only when all final-feature stages fail
        intermediate_eval = {
            name: load_eval_features(encoder, name, "intermediate")
            for name in EVAL_PARENTS
        }
        previous_count = len(candidates)
        add_candidates(
            "W3", encoder, AUGMENTATIONS, BALANCE_SCHEMES, REGULARIZATION,
            "intermediate", intermediate_eval, candidates
        )
        record_stage("W3", candidates[previous_count:])

    return candidates, stages

# Head bundle persistence and command-line entry point
def save_head_bundle(encoder, candidates, stages):
    head_dir = head_dir_path(encoder)
    head_dir.mkdir(parents=True, exist_ok=True)
    manifest_candidates = []

    for index, row in enumerate(candidates):
        model_name = f"candidate_{index:04d}.pkl"

        with (head_dir / model_name).open("wb") as handle:
            pickle.dump(row["model"], handle)

        manifest_candidates.append({
            "index": index,
            "model": model_name,
            "pool": row["pool"],
            "augmentation": row["augmentation"],
            "balance": row["balance"],
            "regularization": row["regularization"],
            "representation": row["representation"],
            "metrics": row["metrics"],
        })

    manifest_path = head_manifest_path(encoder)
    manifest_path.write_text(json.dumps({
        "encoder": encoder,
        "candidates": manifest_candidates,
        "stages": stages,
    }, indent=2) + "\n")

    # Models are persisted separately; free in-memory model instances
    for row in candidates:
        row.pop("model")

def fit_encoder(encoder):
    # Evaluation features are shared by all final-representation stages
    eval_features = {
        name: load_eval_features(encoder, name, "final")
        for name in EVAL_PARENTS
    }

    candidates, stages = run_candidate_stages(encoder, eval_features)
    save_head_bundle(encoder, candidates, stages)
    return [dict(summary, encoder=encoder) for summary in stages]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--encoder", choices=ENCODERS, required=True)
    args = parser.parse_args()

    summaries = fit_encoder(args.encoder)
    print(json.dumps({"pool_summary": summaries}, indent=2))

if __name__ == "__main__":
    main()
