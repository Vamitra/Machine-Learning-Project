import argparse
from dataclasses import asdict, dataclass
import json
import pickle

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score

import config as C
from dataset import (
    AUGMENTATIONS,
    BALANCE_SCHEMES,
    ENCODERS,
    PROBE_EVAL_SPLITS,
    head_dir_path,
    head_manifest_path,
    load_eval_features,
    load_group_map,
    load_train_features,
)
from eval import group_accuracies, worst_group_accuracy

@dataclass(frozen=True)
class ProbeConfig:
    pool: str
    augmentation: str
    balance: str
    regularization: float
    representation: str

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


# Model fitting and candidate evaluation
def evaluate(model, features, include_group_metrics=False):
    y_true = features["y"].astype(int)
    predictions = model.predict(features["probe_features"])

    classes = np.unique(y_true)
    class_accs = {
        str(int(c)): float(np.mean(predictions[y_true == c] == c))
        for c in classes
    }

    metrics = {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, predictions)),
        "worst_class_accuracy": float(min(class_accs.values())) if class_accs else 0.0,
        "class_accuracies": class_accs,
        "positive_rate": float(y_true.mean()),
    }

    if include_group_metrics:
        groups = group_accuracies(y_true, predictions, features["groups"])
        metrics["group_accuracy"] = groups
        metrics["wga"] = worst_group_accuracy(groups)

    if len(classes) == 2:
        metrics["roc_auc"] = float(
            roc_auc_score(y_true, model.predict_proba(features["probe_features"])[:, 1])
        )
    return metrics

def fit_model(x_train, y_train, config, sample_weight=None):
    # Convert the regularization grid value to sklearn's inverse-C parameter
    model = LogisticRegression(
        C=1.0 / config.regularization,
        class_weight=class_weights(y_train, config.balance),
        max_iter=C.PROBE_MAX_ITER,
        solver=C.PROBE_SOLVER,
        random_state=C.PROBE_RANDOM_STATE,
    )

    model.fit(x_train, y_train, sample_weight=sample_weight)
    return model

def evaluate_candidate(x_train, y_train, config, eval_features, sample_weight=None):
    # Fit one candidate, then evaluate it on validation splits and design split D only
    model = fit_model(x_train, y_train, config, sample_weight)

    metrics = {
        name: evaluate(
            model,
            features,
            include_group_metrics=(name == "test_D"),
        )
        for name, features in eval_features.items()
    }
    return model, metrics

def jtt_sample_weights(x_train, y_train, config, lambda_up=C.JTT_LAMBDA_UP):
    # Train an unweighted base model to identify examples JTT should emphasize
    base_model = fit_model(x_train, y_train, config)
    errors = base_model.predict(x_train) != y_train

    weights = np.ones(len(y_train), dtype=np.float64)
    weights[errors] *= lambda_up
    return weights

def diversity_summary(candidates, delta=C.DELTA):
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

def gate_passes(summary, min_acc_spread=C.MIN_ACC_SPREAD, min_near_best=C.MIN_NEAR_BEST):
    # Continue widening until design-split WGA diversity and coverage are adequate
    return (
        summary["test_D_wga_range"] >= min_acc_spread
        and summary["F_delta_test_D"] >= min_near_best
    )

def load_eval_splits(encoder, representation, group_map):
    eval_splits = load_eval_features(encoder, PROBE_EVAL_SPLITS, representation)
    eval_splits["test_D"]["groups"] = np.array(
        [group_map[int(i)] for i in eval_splits["test_D"]["img_ids"]]
    )
    return eval_splits

def run_stage(
    encoder,
    name,
    eval_features,
    regularizations,
    representation,
    sample_weight_fn,
):
    # Enumerate the stage grid, evaluate each candidate, and summarize stage diversity
    stage_candidates = []

    for augmentation in AUGMENTATIONS:
        x_train, y_train = load_train_features(
            encoder, augmentation, representation
        )

        for balance in BALANCE_SCHEMES:
            for regularization in regularizations:
                config = ProbeConfig(
                    name,
                    augmentation,
                    balance,
                    regularization,
                    representation,
                )
                sample_weight = (
                    sample_weight_fn(x_train, y_train, config)
                    if sample_weight_fn is not None
                    else None
                )
                model, metrics = evaluate_candidate(
                    x_train, y_train, config, eval_features, sample_weight
                )
                stage_candidates.append({
                    "config": config,
                    "model": model,
                    "metrics": metrics,
                })

    summary = diversity_summary(stage_candidates, C.DELTA)
    summary["widening_step"] = name
    summary["gate_passed"] = gate_passes(
        summary, C.MIN_ACC_SPREAD, C.MIN_NEAR_BEST
    )
    
    return stage_candidates, summary

def run_candidate_stages(encoder):
    # Keep all candidates from stages evaluated before the gate passes
    candidates = []
    summaries = []
    group_map = load_group_map()

    def execute(name, eval_features, regularizations, representation, sample_weight_fn):
        stage_candidates, summary = run_stage(
            encoder, name, eval_features, regularizations, representation, sample_weight_fn
        )
        candidates.extend(stage_candidates)
        summaries.append(summary)
        return summary["gate_passed"]

    final_eval = load_eval_splits(encoder, "final", group_map)

    if execute("initial", final_eval, C.REGULARIZATION, "final", None):
        return candidates, summaries

    if execute("W1", final_eval, C.WIDENED_REGULARIZATION, "final", None):
        return candidates, summaries

    if execute("W2", final_eval, C.REGULARIZATION, "final", jtt_sample_weights):
        return candidates, summaries

    # Load intermediate features only when all final-feature stages fail
    intermediate_eval = load_eval_splits(encoder, "intermediate", group_map)
    execute("W3", intermediate_eval, C.REGULARIZATION, "intermediate", None)

    return candidates, summaries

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
            **asdict(row["config"]),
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
    candidates, stages = run_candidate_stages(encoder)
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
