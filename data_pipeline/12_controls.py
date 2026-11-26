import argparse
from typing import Any, Dict, List, Tuple

import numpy as np
from sklearn.metrics import balanced_accuracy_score

import config as C
from dataset import (
    AUDIT_MASK_TYPES,
    ENCODERS,
    VAL_SPLITS,
    AuditConfig,
    load_eval_features,
    load_group_map,
    load_head_bundle,
    load_report_json,
    load_val_and_swap_features,
    save_report_json,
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
    cfg: AuditConfig,
    audit_cand: Dict[str, Any],
    representations: Tuple[str, ...],
    wga_e2_ref: float,
) -> Dict[str, Any]:
    """Evaluate constant predictor and temperature scaling control experiments."""
    base_rep = representations[0]
    audit_rep = audit_cand["config"].representation
    group_map = load_group_map()

    raw_val, raw_swap, orig_idx_by_rep = load_val_and_swap_features(
        cfg, representations
    )
    val_dict = {rep: EvalFeatures.from_dict(raw_val[rep]) for rep in representations}
    swap_dict = {rep: EvalFeatures.from_dict(raw_swap[rep]) for rep in representations}

    raw_eval = load_eval_features(cfg.encoder, ("test_E2",), representations=representations)
    e2_dict = {rep: EvalFeatures.from_dict(raw_eval["test_E2"][rep]) for rep in representations}
    e2_groups_by_rep = {
        rep: np.array([group_map[int(i)] for i in feats.img_ids])
        for rep, feats in e2_dict.items()
    }

    return {
        "constant_predictor": evaluate_constant_predictor_control(
            wga_e2_ref=wga_e2_ref,
            e2_feats=e2_dict[base_rep],
            e2_groups=e2_groups_by_rep[base_rep],
            val_feats=val_dict[base_rep],
            swap_feats=swap_dict[base_rep],
        ),
        "temperature_scaling": evaluate_temperature_control(
            model=audit_cand["model"],
            orig=val_dict[audit_rep],
            swap=swap_dict[audit_rep],
            orig_idx=orig_idx_by_rep[audit_rep],
        ),
    }


def save_controls_reports(
    cfg: AuditConfig,
    controls: Dict[str, Any],
) -> None:
    """Persist control results JSON."""
    save_report_json(controls, cfg, C.CONTROLS_FILENAME)


def run_controls(
    encoder: str,
    val_split: str = C.AUDIT_SPLIT,
    audit_mask_type: str = C.AUDIT_MASK_TYPE,
) -> None:
    cfg = AuditConfig(encoder, val_split, audit_mask_type)
    selections_data = load_report_json(cfg, C.SELECTIONS_FILENAME)
    audit_idx = int(selections_data["selections"]["audit"]["selected_index"])
    eval_summary = load_report_json(cfg, C.EVAL_SUMMARY_FILENAME)
    wga_e2_ref = float(eval_summary["reference_candidate"]["wga_e2"])

    candidates = load_head_bundle(encoder, pool=C.AUDIT_CANDIDATE_POOL)
    representations = tuple(dict.fromkeys(c["config"].representation for c in candidates))

    controls = evaluate_controls(cfg, candidates[audit_idx], representations, wga_e2_ref)

    save_controls_reports(cfg, controls)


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
