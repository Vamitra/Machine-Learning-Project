import argparse
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from sklearn.metrics import balanced_accuracy_score

import config as C
from wbcommon import write_json
from dataset import (
    VAL_SPLITS,
    AUDIT_MASK_TYPES,
    ENCODERS,
    load_eval_features,
    load_eval_summary,
    load_group_map,
    load_head_bundle,
    load_selections,
    load_val_and_swap_features,
    report_dir_path,
)
from eval import (
    EvalFeatures,
    audit_metrics_from_probs,
    group_accuracies,
    scaled_logits_to_probs,
    worst_group_accuracy,
)


def evaluate_temperature_control(
    model: Any,
    orig: EvalFeatures,
    swap: EvalFeatures,
    orig_idx: np.ndarray,
    temperatures: Tuple[float, ...] = C.TEMPERATURES,
    probability_epsilon: float = C.PROBABILITY_EPSILON,
) -> List[Dict[str, float]]:
    """Temperature control: rescaling logits by tau > 0 changes S_JS while preserving S_flip."""
    orig_logits = model.decision_function(orig.features)[orig_idx]
    swap_logits = model.decision_function(swap.features)

    if orig_logits.ndim == 1:
        orig_labels = (orig_logits > 0).astype(int)
        swap_labels = (swap_logits > 0).astype(int)
    else:
        orig_labels = orig_logits.argmax(axis=1)
        swap_labels = swap_logits.argmax(axis=1)

    records = []

    for tau in temperatures:
        if tau <= 0:
            raise ValueError(f"Temperature tau must be positive, got {tau}")

        orig_probs = scaled_logits_to_probs(orig_logits, tau)
        swap_probs = scaled_logits_to_probs(swap_logits, tau)
        metrics = audit_metrics_from_probs(
            orig_probs,
            swap_probs,
            probability_epsilon=probability_epsilon,
            orig_labels=orig_labels,
            swapped_labels=swap_labels,
        )
        records.append({"tau": float(tau), "sflip": metrics["sflip"], "sjs": metrics["sjs"]})

    return records


def evaluate_constant_predictor_control(
    wga_e2_ref: float,
    e2_feats: EvalFeatures,
    e2_groups: np.ndarray,
    val_feats: EvalFeatures,
    swap_feats: EvalFeatures,
) -> Dict[str, Any]:
    """Constant predictor control: S_flip = 0 at chance-level balanced accuracy (0.5)."""
    preds_e2 = np.zeros(len(e2_feats.y), dtype=int)
    grp_accs = group_accuracies(e2_feats.y, preds_e2, e2_groups)
    wga_e2_const = worst_group_accuracy(grp_accs)
    n_swaps = len(swap_feats.y)
    sflip_const = float(np.mean(np.zeros(n_swaps, dtype=int) != np.zeros(n_swaps, dtype=int)))
    bal_acc_const = float(balanced_accuracy_score(val_feats.y, np.zeros(len(val_feats.y), dtype=int)))

    return {
        "control_name": "constant_predictor",
        "sflip": sflip_const,
        "balanced_accuracy": bal_acc_const,
        "wga_e2": float(wga_e2_const),
        "group_accuracies_e2": grp_accs,
        "regret": float(wga_e2_ref - wga_e2_const),
    }


def evaluate_controls(
    audit_candidate: Dict[str, Any],
    base_rep: str,
    val_dict: Dict[str, EvalFeatures],
    swap_dict: Dict[str, EvalFeatures],
    orig_idx_by_rep: Dict[str, np.ndarray],
    e2_dict: Dict[str, EvalFeatures],
    e2_groups_by_rep: Dict[str, np.ndarray],
    wga_e2_ref: float,
) -> Dict[str, Any]:
    """Evaluate constant predictor and temperature scaling control experiments."""
    audit_rep = audit_candidate["config"].representation

    return {
        "constant_predictor": evaluate_constant_predictor_control(
            wga_e2_ref=wga_e2_ref,
            e2_feats=e2_dict[base_rep],
            e2_groups=e2_groups_by_rep[base_rep],
            val_feats=val_dict[base_rep],
            swap_feats=swap_dict[base_rep],
        ),
        "temperature_scaling": evaluate_temperature_control(
            model=audit_candidate["model"],
            orig=val_dict[audit_rep],
            swap=swap_dict[audit_rep],
            orig_idx=orig_idx_by_rep[audit_rep],
            temperatures=C.TEMPERATURES,
            probability_epsilon=C.PROBABILITY_EPSILON,
        ),
    }


def save_controls_reports(
    encoder: str,
    config: Dict[str, Any],
    controls: Dict[str, Any],
    eval_summary: Dict[str, Any],
) -> Tuple[Path, Path]:
    """Persist control results JSON and the complete unified summary JSON."""
    out_dir = report_dir_path(
        encoder=encoder,
        val_split=config["val_split"],
        audit_mask_type=config["audit_mask_type"],
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    controls_path = out_dir / "controls.json"
    write_json(controls, controls_path)

    unified_summary = {
        **config,
        "pool_mask_count": int(eval_summary["pool_mask_count"]),
        "reference_candidate": eval_summary.get("reference_candidate", {}),
        "selectors": eval_summary.get("selectors", []),
        "controls": controls,
    }
    
    summary_path = out_dir / "summary.json"
    write_json(unified_summary, summary_path)

    return controls_path, summary_path


def run_controls(
    encoder: str,
    val_split: str = C.AUDIT_SPLIT,
    audit_mask_type: str = C.AUDIT_MASK_TYPE,
) -> Dict[str, Any]:
    selections, _ = load_selections(encoder=encoder, val_split=val_split, audit_mask_type=audit_mask_type)
    audit_idx = selections["audit"][0]
    eval_summary = load_eval_summary(encoder=encoder, val_split=val_split, audit_mask_type=audit_mask_type)
    wga_e2_ref = float(eval_summary["reference_candidate"]["wga_e2"])
    candidates = load_head_bundle(encoder, pool=C.AUDIT_CANDIDATE_POOL)

    audit_cand = candidates[audit_idx]
    representations = tuple(dict.fromkeys(c["config"].representation for c in candidates))
    base_rep = representations[0]
    group_map = load_group_map()

    raw_val, raw_swap, orig_idx_by_rep = load_val_and_swap_features(
        encoder, val_split, audit_mask_type, representations
    )
    
    val_dict = {rep: EvalFeatures.from_dict(raw_val[rep]) for rep in representations}
    swap_dict = {rep: EvalFeatures.from_dict(raw_swap[rep]) for rep in representations}

    raw_eval = load_eval_features(encoder, ("test_E2",), representations=representations)
    e2_dict = {rep: EvalFeatures.from_dict(raw_eval["test_E2"][rep]) for rep in representations}
    
    e2_groups_by_rep = {
        rep: np.array([group_map[int(i)] for i in feats.img_ids])
        for rep, feats in e2_dict.items()
    }

    controls = evaluate_controls(
        audit_candidate=audit_cand,
        base_rep=base_rep,
        val_dict=val_dict,
        swap_dict=swap_dict,
        orig_idx_by_rep=orig_idx_by_rep,
        e2_dict=e2_dict,
        e2_groups_by_rep=e2_groups_by_rep,
        wga_e2_ref=wga_e2_ref,
    )

    config = {
        "val_split": val_split,
        "audit_mask_type": audit_mask_type,
    }

    save_controls_reports(
        encoder=encoder,
        config=config,
        controls=controls,
        eval_summary=eval_summary,
    )

    return controls


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--encoder", choices=ENCODERS, required=True)
    parser.add_argument("--val-split", choices=VAL_SPLITS, default=C.AUDIT_SPLIT)
    parser.add_argument("--audit-mask-type", choices=AUDIT_MASK_TYPES, default=C.AUDIT_MASK_TYPE)
    args = parser.parse_args()

    run_controls(
        encoder=args.encoder,
        val_split=args.val_split,
        audit_mask_type=args.audit_mask_type,
    )


if __name__ == "__main__":
    main()
