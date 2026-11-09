import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score

from . import config as C
from .dataset import ENCODERS, load_features

# Metadata
BALANCE_SCHEMES = ("none", "balanced", "sqrt_balanced")
AUGMENTATIONS = ("none", "reference", "sam")
REPRESENTATIONS = ("final", "intermediate")
AUDIT_MASK_TYPES = ("reference", "sam")
EVAL_PARENTS = {
    "val_bal": ("val_bal", None),
    "val_sp": ("val_bal", "val_sp"),
    "test_D": ("test", "test_D"),
    "test_E": ("test", "test_E"),
}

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

PROBABILITY_EPSILON = 1e-12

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

    if augmentation == "none":
        return base[representation], base["y"]

    # Append swapped examples while keeping feature dimensions compatible
    swapped = load_features(encoder, f"swap_{augmentation}", "train")

    return (
        np.concatenate((base[representation], swapped[representation])),
        np.concatenate((base["y"], swapped["y"]))
    )

def load_eval_features(encoder, name, representation):
    # Resolve the requested evaluation split and representation
    parent, subset = EVAL_PARENTS[name]
    features = load_features(encoder, "original", parent, subset=subset)

    features["probe_features"] = features[representation]
    return features

def load_audit_features(encoder, mask_type):
    original = {
        representation: load_eval_features(
            encoder, C.AUDIT_SPLIT, representation
        )
        for representation in REPRESENTATIONS
    }
    
    swapped = {
        representation: load_features(
            encoder, f"swap_{mask_type}", C.AUDIT_SPLIT
        )
        for representation in REPRESENTATIONS
    }

    for representation, features in swapped.items():
        features["probe_features"] = features[representation]

    return {
        representation: {
            "original": original[representation],
            "swapped": swapped[representation],
        }
        for representation in REPRESENTATIONS
    }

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

def audit_metrics(model, audit_features):
    original = audit_features["original"]
    swapped = audit_features["swapped"]

    # Score the original and swapped audit images with the same trained head
    original_probs = model.predict_proba(original["probe_features"])
    swapped_probs = model.predict_proba(swapped["probe_features"])

    # Match each swapped image to its original image by validation image ID
    original_by_id = {
        int(img_id): probs
        for img_id, probs in zip(original["img_ids"], original_probs)
    }

    try:
        original_probs_for_swaps = np.asarray([
            original_by_id[int(img_id)] for img_id in swapped["img_ids"]
        ])
    except KeyError as error:
        raise ValueError("audit swaps contain an unknown validation img_id") from error

    original_labels = original_probs_for_swaps.argmax(axis=1)
    swapped_labels = swapped_probs.argmax(axis=1)

    # SFlip measures how often the predicted class changes after swapping
    sflip = float(np.mean(original_labels != swapped_labels))

    # Clip and renormalize probabilities before computing JS divergence so
    # zero-probability classes cannot produce invalid logarithms
    original_safe = np.clip(
        original_probs_for_swaps, PROBABILITY_EPSILON, 1.0
    )
    swapped_safe = np.clip(
        swapped_probs, PROBABILITY_EPSILON, 1.0
    )
    original_safe /= original_safe.sum(axis=1, keepdims=True)
    swapped_safe /= swapped_safe.sum(axis=1, keepdims=True)

    # Compare each pair of distributions against their midpoint
    midpoint_safe = (original_safe + swapped_safe) / 2.0
    js = 0.5 * np.sum(
        original_safe * np.log2(original_safe / midpoint_safe), axis=1
    ) + 0.5 * np.sum(
        swapped_safe * np.log2(swapped_safe / midpoint_safe), axis=1
    )

    return {"sflip": sflip, "sjs": float(np.mean(js))}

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

    # Count candidates close to the best validation balanced accuracy
    for validation in ("val_bal", "val_sp"):
        best = max(row["metrics"][validation]["balanced_accuracy"] for row in candidates)
        summary[f"best_{validation}_acc_bal"] = best
        summary[f"F_delta_{validation}"] = sum(
            best - row["metrics"][validation]["balanced_accuracy"] <= delta
            for row in candidates
        )
        
    summary = {
        "F_e": len(candidates),
        "test_D_wga_min": min(wga_values),
        "test_D_wga_max": max(wga_values),
        "test_D_wga_range": max(wga_values) - min(wga_values),
    }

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

# Staged pool expansion and selection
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

# Report generation and command-line entry point
def head_manifest_path(output_dir, encoder, heads_dir=None):
    root = output_dir / "heads" if heads_dir is None else Path(heads_dir)
    return root / f"{encoder}.json"

def save_head_bundle(output_dir, encoder, candidates, stages, heads_dir=None):
    root = output_dir / "heads" if heads_dir is None else Path(heads_dir)
    head_dir = root / encoder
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

    manifest_path = head_manifest_path(output_dir, encoder, heads_dir)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    manifest_path.write_text(json.dumps({
        "encoder": encoder,
        "candidates": manifest_candidates,
        "stages": stages,
    }, indent=2) + "\n")

    # Models are persisted separately; reports should remain JSON-serializable
    for row in candidates:
        row.pop("model")

def load_head_bundle(output_dir, encoder, heads_dir=None):
    manifest_path = head_manifest_path(output_dir, encoder, heads_dir)

    if not manifest_path.exists():
        raise FileNotFoundError(
            f"saved heads not found: {manifest_path}; run with --train-only first"
        )

    manifest = json.loads(manifest_path.read_text())
    candidates = []
    head_dir = manifest_path.parent / encoder

    for entry in manifest["candidates"]:
        with (head_dir / entry["model"]).open("rb") as handle:
            model = pickle.load(handle)

        candidates.append({
            key: entry[key]
            for key in (
                "pool", "augmentation", "balance", "regularization",
                "representation", "metrics",
            )
        })
        candidates[-1]["model"] = model

    return candidates, manifest["stages"]

def select_candidate(candidates):
    best_accuracy = max(
        row["metrics"]["val_bal"]["balanced_accuracy"]
        for row in candidates
    )

    feasible = [
        row for row in candidates
        if row["metrics"]["val_bal"]["balanced_accuracy"]
        >= best_accuracy - DELTA
    ]

    # Stable candidate order is the prespecified configuration tie-breaker.
    order = {id(row): index for index, row in enumerate(candidates)}

    ranked = sorted(feasible, key=lambda row: (
        row["metrics"]["audit"]["sflip"],
        order[id(row)],
    ))

    selected = ranked[0]
    selected["evaluation"] = selected.pop("metrics")
    selected.pop("model")
    
    return selected

def write_reports(output_dir, encoder, candidates, pool_summaries, selected, stages):
    output_dir.mkdir(parents=True, exist_ok=True)

    # Flatten candidate metrics into the compact CSV report schema
    candidate_rows = []

    for row in candidates:
        evaluation = row["metrics"] if "metrics" in row else row["evaluation"]
        candidate_rows.append({
            "pool": row["pool"],
            "augmentation": row["augmentation"],
            "balance": row["balance"],
            "regularization": row["regularization"],
            "val_bal_acc_bal": evaluation["val_bal"]["balanced_accuracy"],
            "val_sp_acc_bal": evaluation["val_sp"]["balanced_accuracy"],
            "audit_sflip": evaluation.get("audit", {}).get("sflip"),
            "audit_sjs": evaluation.get("audit", {}).get("sjs"),
            "test_D_wga": evaluation["test_D"]["wga"],
            "audit_mask_type": evaluation.get("audit_mask_type"),
        })

    pd.DataFrame(candidate_rows).to_csv(
        output_dir / f"{encoder}_candidates.csv", index=False
    )

    pd.DataFrame(pool_summaries).to_csv(
        output_dir / f"{encoder}_pool_summary.csv", index=False
    )

    # Keep the selected model, full metrics, pool summary, and stage history together
    (output_dir / f"{encoder}_selected.json").write_text(
        json.dumps({"selected": selected, "pool_summary": pool_summaries,
                    "stages": stages}, indent=2) + "\n"
    )

def fit_encoder(encoder):
    # Evaluation features are shared by all final-representation stages
    eval_features = {
        name: load_eval_features(encoder, name, "final")
        for name in EVAL_PARENTS
    }

    candidates, stages = run_candidate_stages(encoder, eval_features)
    save_head_bundle(
        C.LINEAR_PROBE_REPORT_DIR, encoder, candidates, stages, C.HEADS_DIR
    )
    pool_summaries = [dict(summary, encoder=encoder) for summary in stages]

    write_reports(
        C.LINEAR_PROBE_REPORT_DIR, encoder, candidates, pool_summaries, None, stages
    )
    
    return pool_summaries, None

def audit_encoder(encoder, audit_mask_type):
    candidates, stages = load_head_bundle(
        C.LINEAR_PROBE_REPORT_DIR, encoder, C.HEADS_DIR
    )
    audit_features = load_audit_features(encoder, audit_mask_type)

    for row in candidates:
        row["metrics"]["audit"] = audit_metrics(
            row["model"], audit_features[row["representation"]]
        )
        row["metrics"]["audit_mask_type"] = audit_mask_type

    pool_summaries = [dict(summary, encoder=encoder) for summary in stages]
    selected = select_candidate(candidates)

    write_reports(
        C.LINEAR_PROBE_REPORT_DIR, encoder, candidates, pool_summaries, selected, stages
    )
    
    return pool_summaries, selected

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--encoder", choices=ENCODERS, required=True)
    parser.add_argument(
        "--audit-mask-type", choices=AUDIT_MASK_TYPES,
        default=C.AUDIT_MASK_TYPE,
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--train-only", action="store_true",
        help="fit and persist all candidate heads without audit scoring",
    )
    mode.add_argument(
        "--audit-only", action="store_true",
        help="load persisted heads and score them on validation swaps",
    )
    args = parser.parse_args()

    if args.audit_only:
        summaries, selected = audit_encoder(args.encoder, args.audit_mask_type)
    elif args.train_only:
        summaries, selected = fit_encoder(args.encoder)
    else:
        manifest = head_manifest_path(
            C.LINEAR_PROBE_REPORT_DIR, args.encoder, C.HEADS_DIR
        )

        if not manifest.exists():
            fit_encoder(args.encoder)

        summaries, selected = audit_encoder(args.encoder, args.audit_mask_type)
    print(json.dumps({"pool_summary": summaries, "selected": selected}, indent=2))

if __name__ == "__main__":
    main()
