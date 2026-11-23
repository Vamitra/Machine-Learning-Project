import argparse
from dataclasses import asdict, dataclass
import pickle

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score


import config as C
from wbcommon import write_json
from dataset import (
    AUGMENTATIONS,
    BALANCE_SCHEMES,
    ENCODERS,
    head_dir_path,
    head_manifest_path,
    load_eval_features,
    load_group_map,
    load_train_features,
)
from eval import gate_passes, group_accuracies, worst_group_accuracy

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

def jtt_sample_weights(x_train, y_train, base_model, lambda_up=C.JTT_LAMBDA_UP):
    errors = base_model.predict(x_train) != y_train

    weights = np.ones(len(y_train), dtype=np.float64)
    weights[errors] *= lambda_up

    return weights

def evaluate_design_wga(model, design_features):
    predictions = model.predict(design_features["probe_features"])
    groups = group_accuracies(design_features["y"], predictions, design_features["groups"])

    return worst_group_accuracy(groups)

def evaluate_val_bal_acc(model, val_bal_features):
    predictions = model.predict(val_bal_features["probe_features"])
    return float(balanced_accuracy_score(val_bal_features["y"].astype(int), predictions))

def compute_diversity_metrics(
    wga_values,
    val_bal_values,
    delta=C.DELTA,
):
    wga_range = max(wga_values) - min(wga_values)
    best = max(val_bal_values)
    near_best = sum(best - val <= delta for val in val_bal_values)

    return wga_range, near_best

def load_design_features(encoder, representation, group_map):
    features = load_eval_features(encoder, "test_D", representation)
    features["groups"] = np.array(
        [group_map[int(i)] for i in features["img_ids"]]
    )
    
    return features

def run_stage(
    encoder,
    name,
    design_features,
    val_bal_features,
    regularizations,
    representation,
    sample_weight_fn,
):
    # Enumerate the stage grid, fit each candidate, and evaluate design WGA and val_bal balanced accuracy for diversity gating
    stage_candidates = []
    wga_values = []
    val_bal_values = []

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
                model = fit_model(x_train, y_train, config, sample_weight)
                stage_candidates.append({
                    "config": config,
                    "model": model,
                })
                wga = evaluate_design_wga(model, design_features)
                wga_values.append(wga)
                val_bal_acc = evaluate_val_bal_acc(model, val_bal_features)
                val_bal_values.append(val_bal_acc)

    wga_range, near_best = compute_diversity_metrics(wga_values, val_bal_values)
    passed = gate_passes(wga_range, near_best)
    return stage_candidates, passed

def run_candidate_stages(encoder):
    # Keep all candidates from stages evaluated before the diversity gate passes
    candidates = []
    group_map = load_group_map()
    val_bal_by_rep = load_eval_features(encoder, "val_bal")

    def execute(name, design_features, regularizations, representation, sample_weight_fn):
        stage_candidates, passed = run_stage(
            encoder,
            name,
            design_features,
            val_bal_by_rep[representation],
            regularizations,
            representation,
            sample_weight_fn,
        )
        candidates.extend(stage_candidates)
        return passed

    final_design = load_design_features(encoder, "final", group_map)

    if execute("initial", final_design, C.REGULARIZATION, "final", None):
        return candidates

    # Store the initial heads for W2 sample weighting
    initial_heads = {
        (c["config"].augmentation, c["config"].balance, c["config"].regularization): c["model"]
        for c in candidates
    }

    if execute("W1", final_design, C.WIDENED_REGULARIZATION, "final", None):
        return candidates

    def w2_sample_weights(x_train, y_train, config):
        base_model = initial_heads[(config.augmentation, config.balance, config.regularization)]
        
        return jtt_sample_weights(x_train, y_train, base_model)

    if execute("W2", final_design, C.REGULARIZATION, "final", w2_sample_weights):
        return candidates

    # Load intermediate features as last stage
    intermediate_design = load_design_features(encoder, "intermediate", group_map)
    execute("W3", intermediate_design, C.REGULARIZATION, "intermediate", None)

    return candidates

# Head bundle persistence and command-line entry point
def save_head_bundle(encoder, candidates):
    head_dir = head_dir_path(encoder)
    head_dir.mkdir(parents=True, exist_ok=True)
    manifest_candidates = []

    for index, row in enumerate(candidates):
        model_name = f"candidate_{index:04d}.pkl"

        with (head_dir / model_name).open("wb") as handle:
            pickle.dump(row["model"], handle)

        manifest_candidates.append({
            "model": model_name,
            **asdict(row["config"]),
        })

    manifest_path = head_manifest_path(encoder)
    write_json(manifest_candidates, manifest_path)

def fit_encoder(encoder):
    candidates = run_candidate_stages(encoder)
    save_head_bundle(encoder, candidates)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--encoder", choices=ENCODERS, required=True)
    args = parser.parse_args()

    fit_encoder(args.encoder)

if __name__ == "__main__":
    main()
