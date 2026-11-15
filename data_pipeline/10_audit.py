import argparse
import json
import pickle

import numpy as np
import pandas as pd

import config as C
import dataset as D
from dataset import head_dir_path, head_manifest_path

AUDIT_MASK_TYPES = ("reference", "sam")
DELTA = 0.01
PROBABILITY_EPSILON = 1e-12

def load_head_bundle(encoder):
    manifest_path = head_manifest_path(encoder)

    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Saved heads not found: {manifest_path}."
        )

    manifest = json.loads(manifest_path.read_text())
    candidates = []
    head_dir = head_dir_path(encoder)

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
        if row["metrics"]["val_bal"]["balanced_accuracy"] >= best_accuracy - DELTA
    ]

    order = {id(row): index for index, row in enumerate(candidates)}
    ranked = sorted(feasible, key=lambda row: (
        row["metrics"]["audit"]["sflip"],
        order[id(row)],
    ))

    selected = ranked[0]
    selected["evaluation"] = selected.pop("metrics")
    selected.pop("model")
    return selected

def write_reports(encoder, candidates, pool_summaries, selected, stages):
    C.LINEAR_PROBE_REPORT_DIR.mkdir(parents=True, exist_ok=True)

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
            "audit_sflip": evaluation["audit"]["sflip"],
            "audit_sjs": evaluation["audit"]["sjs"],
            "test_D_wga": evaluation["test_D"]["wga"],
            "audit_mask_type": evaluation.get("audit_mask_type"),
        })

    pd.DataFrame(candidate_rows).to_csv(
        C.LINEAR_PROBE_REPORT_DIR / f"{encoder}_candidates.csv", index=False
    )
    
    pd.DataFrame(pool_summaries).to_csv(
        C.LINEAR_PROBE_REPORT_DIR / f"{encoder}_pool_summary.csv", index=False
    )
    
    (C.LINEAR_PROBE_REPORT_DIR / f"{encoder}_selected.json").write_text(
        json.dumps({"selected": selected, "pool_summary": pool_summaries,
                    "stages": stages}, indent=2) + "\n"
    )

def audit_metrics(model, audit_features):
    original = audit_features["original"]
    swapped = audit_features["swapped"]

    original_probs = model.predict_proba(original["probe_features"])
    swapped_probs = model.predict_proba(swapped["probe_features"])

    original_by_id = {
        int(img_id): probs
        for img_id, probs in zip(original["img_ids"], original_probs)
    }

    try:
        original_probs_for_swaps = np.asarray([
            original_by_id[int(img_id)] for img_id in swapped["img_ids"]
        ])
    except KeyError as error:
        raise ValueError("Audit swaps contain an unknown validation img_id") from error

    original_labels = original_probs_for_swaps.argmax(axis=1)
    swapped_labels = swapped_probs.argmax(axis=1)

    sflip = float(np.mean(original_labels != swapped_labels))

    original_safe = np.clip(original_probs_for_swaps, PROBABILITY_EPSILON, 1.0)
    swapped_safe = np.clip(swapped_probs, PROBABILITY_EPSILON, 1.0)
    original_safe /= original_safe.sum(axis=1, keepdims=True)
    swapped_safe /= swapped_safe.sum(axis=1, keepdims=True)

    midpoint_safe = (original_safe + swapped_safe) / 2.0
    js = 0.5 * np.sum(
        original_safe * np.log2(original_safe / midpoint_safe), axis=1
    ) + 0.5 * np.sum(
        swapped_safe * np.log2(swapped_safe / midpoint_safe), axis=1
    )

    return {"sflip": sflip, "sjs": float(np.mean(js))}

def audit_encoder(encoder, audit_mask_type):
    candidates, stages = load_head_bundle(encoder)
    audit_features = D.load_audit_features(encoder, audit_mask_type)

    for row in candidates:
        row["metrics"]["audit"] = audit_metrics(
            row["model"], audit_features[row["representation"]]
        )
        row["metrics"]["audit_mask_type"] = audit_mask_type

    pool_summaries = [dict(summary, encoder=encoder) for summary in stages]
    selected = select_candidate(candidates)

    write_reports(encoder, candidates, pool_summaries, selected, stages)

    return pool_summaries, selected

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--encoder", choices=D.ENCODERS, required=True)
    parser.add_argument(
        "--audit-mask-type", choices=AUDIT_MASK_TYPES,
        default=C.AUDIT_MASK_TYPE,
    )
    args = parser.parse_args()

    summaries, selected = audit_encoder(args.encoder, args.audit_mask_type)
    print(json.dumps({"pool_summary": summaries, "selected": selected}, indent=2))

if __name__ == "__main__":
    main()
