import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score

from . import config as C
from .dataset import ENCODERS, load_features

# Probe configuration
REGULARIZATION = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)
WIDENED_REGULARIZATION = (1e-6, 1e-5, 10.0, 100.0, 1000.0)
BALANCE_SCHEMES = ("none", "balanced", "sqrt_balanced")
AUGMENTATIONS = ("none", "reference")
# AUGMENTATIONS = ("none", "reference", "sam")
DELTA = 0.01
MIN_WGA_SPREAD = 0.10
MIN_NEAR_BEST = 3
JTT_ALPHA = 10.0
EVAL_PARENTS = {
    "val_bal": ("val_bal", None),
    "val_sp": ("val_bal", "val_sp"),
    "test_D": ("test", "test_D"),
    "test_E": ("test", "test_E"),
}

# Feature loading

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

def load_train_features(encoder, augmentation, representation):
    # Load the original training representation requested by the probe
    base = load_features(encoder, "original", "train")
    key = "final" if representation == "final" else "intermediate"

    if augmentation == "none":
        return base[key], base["y"]

    # Append swapped examples while keeping feature dimensions compatible
    swapped = load_features(encoder, f"swap_{augmentation}", "train")
    
    return (np.concatenate((base[key], swapped[key])),
            np.concatenate((base["y"], swapped["y"]))
    )

def load_eval_features(encoder, name, representation):
    # Resolve the requested evaluation split and representation
    parent, subset = EVAL_PARENTS[name]
    features = load_features(encoder, "original", parent, subset=subset)
    key = "final" if representation == "final" else "intermediate"

    features["probe_features"] = features[key]
    return features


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

def evaluate(model, features):
    # Generate predictions once and reuse them for all classification metrics
    y_true = features["y"].astype(int)
    predictions = model.predict(features["probe_features"])

    groups = group_metrics(y_true, predictions, features["img_ids"])
    metrics = {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, predictions)),
        "positive_rate": float(y_true.mean()),
        "group_accuracy": groups,
        "wga": min(groups.values()),
    }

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
        max_iter=2000,
        solver="lbfgs",
        random_state=202,
    )

    model.fit(x_train, y_train, sample_weight=sample_weight)
    return model

def evaluate_candidate(x_train, y_train, regularization, balance,
                       eval_features, sample_weight=None):
    # Fit one candidate, then evaluate it consistently on every split
    model = fit_model(x_train, y_train, regularization, balance, sample_weight)

    metrics = {
        name: evaluate(model, features)
        for name, features in eval_features.items()
    }
    return model, metrics

# Candidate pool construction

def add_candidate(candidates, models, key, pool, augmentation, balance,
                  regularization, representation, model, metrics, jtt_alpha=None):
    # Keep candidate metadata and its fitted model indexed by the same key
    candidate = {
        "candidate": key,
        "pool": pool,
        "augmentation": augmentation,
        "balance": balance,
        "regularization": regularization,
        "representation": representation,
        "metrics": metrics,
    }

    if jtt_alpha is not None:
        candidate["jtt_alpha"] = jtt_alpha

    candidates.append(candidate)
    models[key] = model

def jtt_sample_weights(x_train, y_train, regularization, balance, alpha):
    # Train an unweighted base model to identify examples JTT should emphasize
    base_model = fit_model(x_train, y_train, regularization, balance)
    errors = base_model.predict(x_train) != y_train

    weights = np.ones(len(y_train), dtype=np.float64)
    weights[errors] += alpha
    return weights

def add_candidates(pool, encoder, augmentations, balances, regularizations,
                   representation, eval_features, candidates, models,
                   key_prefix=None, sample_weight_factory=None, jtt_alpha=None):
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

                key_name = key_prefix or pool
                representation_suffix = "" if key_prefix else f"__{representation}"
                key = (
                    f"{key_name}__{augmentation}__{balance}__"
                    f"{regularization:g}{representation_suffix}"
                )

                model, metrics = evaluate_candidate(
                    x_train, y_train, regularization, balance, eval_features,
                    sample_weight
                )
                add_candidate(
                    candidates, models, key, pool, augmentation, balance,
                    regularization, representation, model, metrics, jtt_alpha
                )

def diversity_summary(candidates, delta):
    # Measure the observed WGA spread across the complete candidate pool
    wga_values = [row["metrics"]["test_D"]["wga"] for row in candidates]
    summary = {
        "F_e": len(candidates),
        "wga_D_min": min(wga_values),
        "wga_D_max": max(wga_values),
        "wga_D_range": max(wga_values) - min(wga_values),
        "wga_D_range_points": 100 * (max(wga_values) - min(wga_values)),
    }

    # Count candidates close to the best validation balanced accuracy
    for validation in ("val_bal", "val_sp"):
        best = max(row["metrics"][validation]["balanced_accuracy"] for row in candidates)
        summary[f"best_{validation}_acc_bal"] = best
        summary[f"F_delta_{validation}"] = sum(
            best - row["metrics"][validation]["balanced_accuracy"] <= delta
            for row in candidates
        )
    return summary

def gate_passes(summary, min_wga_spread, min_near_best):
    # Continue widening until both diversity and near-best coverage are adequate
    return (
        summary["wga_D_range"] >= min_wga_spread
        and summary["F_delta_val_bal"] >= min_near_best
        and summary["F_delta_val_sp"] >= min_near_best
    )


# Staged pool expansion and selection

def run_candidate_stages(encoder, eval_features):
    # Accumulate one shared pool so each later stage is compared with earlier ones
    candidates, models = [], {}
    stages = []

    def record_stage(name):
        stages.append((name, diversity_summary(candidates, DELTA)))

    # Each tuple describes one widening step; W3 is loaded lazily below
    stages_to_run = [
        ("initial", REGULARIZATION, "final", eval_features, None, None),
        ("W1", WIDENED_REGULARIZATION, "final", eval_features, None, None),
        ("W2", REGULARIZATION, "final", eval_features, "jtt", JTT_ALPHA),
    ]

    for name, regularizations, representation, stage_eval, key_prefix, jtt_alpha in stages_to_run:
        add_candidates(
            name, encoder, AUGMENTATIONS, BALANCE_SCHEMES, regularizations,
            representation, stage_eval, candidates, models, key_prefix,
            (lambda x, y, regularization, balance: jtt_sample_weights(
                x, y, regularization, balance, JTT_ALPHA
            )) if key_prefix == "jtt" else None,
            jtt_alpha,
        )
        record_stage(name)

        if gate_passes(stages[-1][1], MIN_WGA_SPREAD, MIN_NEAR_BEST):
            break
    else:
        # Load intermediate features only when all final-feature stages fail
        intermediate_eval = {
            name: load_eval_features(encoder, name, "intermediate")
            for name in EVAL_PARENTS
        }
        add_candidates(
            "W3", encoder, AUGMENTATIONS, BALANCE_SCHEMES, REGULARIZATION,
            "intermediate", intermediate_eval, candidates, models
        )
        record_stage("W3")

    return candidates, stages

def build_pool_summary(encoder, candidates, stages):
    # Add encoder-level decisions to the measured pool statistics
    summary = diversity_summary(candidates, DELTA)
    summary["encoder"] = encoder
    summary["widening_step_reached"] = stages[-1][0]
    summary["gate_passed"] = gate_passes(
        summary, MIN_WGA_SPREAD, MIN_NEAR_BEST
    )

    summary["selector_creditable"] = (
        summary["F_delta_val_bal"] > 1
        and summary["F_delta_val_sp"] > 1
    )
    return summary


# Report generation and command-line entry point

def select_candidate(candidates):
    # Rank by validation WGA, then use balanced and raw accuracy as tie-breakers
    candidates.sort(key=lambda row: (
        -row["metrics"]["val_bal"]["wga"],
        -row["metrics"]["val_bal"]["balanced_accuracy"],
        -row["metrics"]["val_bal"]["accuracy"],
    ))

    selected = candidates[0]
    selected["evaluation"] = selected.pop("metrics")
    return selected

def write_reports(output_dir, encoder, candidates, pool_summary, selected, stages):
    output_dir.mkdir(parents=True, exist_ok=True)

    def metric(evaluation, name):
        return evaluation[name]

    # Flatten candidate metrics into the compact CSV report schema
    candidate_rows = []
    for row in candidates:
        evaluation = row["metrics"] if "metrics" in row else row["evaluation"]
        candidate_rows.append({
            "candidate": row["candidate"],
            "pool": row["pool"],
            "augmentation": row["augmentation"],
            "balance": row["balance"],
            "regularization": row["regularization"],
            "representation": row["representation"],
            "val_bal_wga": metric(evaluation["val_bal"], "wga"),
            "val_bal_acc_bal": metric(evaluation["val_bal"], "balanced_accuracy"),
            "val_sp_acc_bal": metric(evaluation["val_sp"], "balanced_accuracy"),
            "test_D_wga": metric(evaluation["test_D"], "wga"),
        })

    pd.DataFrame(candidate_rows).to_csv(
        output_dir / f"{encoder}_candidates.csv", index=False
    )
    
    pd.DataFrame([pool_summary]).to_csv(
        output_dir / f"{encoder}_pool_summary.csv", index=False
    )

    # Keep the selected model, full metrics, pool summary, and stage history together
    (output_dir / f"{encoder}_selected.json").write_text(
        json.dumps({"selected": selected, "pool_summary": pool_summary,
                    "stages": stages}, indent=2) + "\n"
    )

def fit_encoder(args, encoder):
    # Evaluation features are shared by all final-representation stages
    eval_features = {
        name: load_eval_features(encoder, name, "final")
        for name in EVAL_PARENTS
    }

    candidates, stages = run_candidate_stages(encoder, eval_features)
    pool_summary = build_pool_summary(encoder, candidates, stages)
    selected = select_candidate(candidates)

    write_reports(Path(args.output), encoder, candidates, pool_summary, selected, stages)
    return pool_summary, selected

def main():
    # Encoder and output location are operational settings; probe values are fixed above
    parser = argparse.ArgumentParser()
    parser.add_argument("--encoder", choices=ENCODERS, default="clip_vitb16")
    parser.add_argument("--output", default=str(C.REPORT_DIR / "linear_probe"))
    args = parser.parse_args()

    summary, selected = fit_encoder(args, args.encoder)
    print(json.dumps({"pool_summary": summary, "selected": selected}, indent=2))

if __name__ == "__main__":
    main()
