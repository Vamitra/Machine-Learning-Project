import argparse
import json

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score

import config as C
from dataset import (
    ENCODERS,
    PROBE_EVAL_SPLITS,
    head_manifest_path,
    load_eval_features,
    load_group_map,
    load_head_bundle,
)
from eval import group_accuracies, worst_group_accuracy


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
    # Check whether design-split WGA diversity and coverage criteria were satisfied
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


def load_eval_splits_by_representation(encoder, candidates):
    representations = tuple(dict.fromkeys(c["representation"] for c in candidates))
    group_map = load_group_map()
    return {
        rep: load_eval_splits(encoder, rep, group_map)
        for rep in representations
    }


def evaluate_candidates(candidates, eval_splits_by_rep):
    for cand in candidates:
        eval_splits = eval_splits_by_rep[cand["representation"]]
        cand["metrics"] = {
            name: evaluate(
                cand["model"],
                features,
                include_group_metrics=(name == "test_D"),
            )
            for name, features in eval_splits.items()
        }


def summarize_stages(candidates):
    stages = []
    pool_names = list(dict.fromkeys(c["pool"] for c in candidates))

    for name in pool_names:
        stage_candidates = [c for c in candidates if c["pool"] == name]
        summary = diversity_summary(stage_candidates, C.DELTA)
        summary["widening_step"] = name
        summary["gate_passed"] = gate_passes(
            summary, C.MIN_ACC_SPREAD, C.MIN_NEAR_BEST
        )
        stages.append(summary)

    return stages


def build_evaluated_manifest(encoder, candidates, stages):
    manifest_path = head_manifest_path(encoder)
    
    if not manifest_path.exists():
        raise FileNotFoundError(f"Head manifest not found: {manifest_path}")

    manifest_data = json.loads(manifest_path.read_text())
    metrics_by_index = {c["index"]: c["metrics"] for c in candidates}

    for entry in manifest_data.get("candidates", []):
        idx = entry.get("index")
        if idx in metrics_by_index:
            entry["metrics"] = metrics_by_index[idx]

    manifest_data["stages"] = stages
    return manifest_data


def _build_candidate_rows(candidates):
    candidate_rows = []

    for row in candidates:
        candidate_rows.append({
            "index": row["index"],
            "pool": row["pool"],
            "augmentation": row["augmentation"],
            "balance": row["balance"],
            "regularization": row["regularization"],
            "representation": row["representation"],
            "val_bal_acc_bal": row["metrics"]["val_bal"]["balanced_accuracy"],
            "val_sp_acc_bal": row["metrics"]["val_sp"]["balanced_accuracy"],
            "test_D_wga": row["metrics"]["test_D"]["wga"],
        })

    return candidate_rows


def save_reports(encoder, candidates, pool_summaries, manifest_data):
    out_dir = C.LINEAR_PROBE_REPORT_DIR / encoder
    out_dir.mkdir(parents=True, exist_ok=True)

    (out_dir / "manifest.json").write_text(json.dumps(manifest_data, indent=2) + "\n")
    candidate_rows = _build_candidate_rows(candidates)
    pd.DataFrame(candidate_rows).to_csv(out_dir / "candidates.csv", index=False)
    pd.DataFrame(pool_summaries).to_csv(out_dir / "pool_summary.csv", index=False)


def evaluate_cached_heads(encoder):
    candidates, _ = load_head_bundle(encoder)

    if not candidates:
        raise ValueError(f"No cached heads found for encoder '{encoder}'")

    eval_splits_by_rep = load_eval_splits_by_representation(encoder, candidates)
    evaluate_candidates(candidates, eval_splits_by_rep)
    stages = summarize_stages(candidates)
    pool_summaries = [dict(summary, encoder=encoder) for summary in stages]

    manifest_data = build_evaluated_manifest(encoder, candidates, stages)
    save_reports(encoder, candidates, pool_summaries, manifest_data)


def main():
    parser = argparse.ArgumentParser(
        description="Compute and persist evaluation metrics for cached linear probe heads."
    )
    parser.add_argument("--encoder", choices=ENCODERS, required=True)
    args = parser.parse_args()

    evaluate_cached_heads(args.encoder)


if __name__ == "__main__":
    main()
