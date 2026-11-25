import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import accuracy_score, balanced_accuracy_score

import config as C
from wbcommon import write_json
from dataset import (
    VAL_SPLITS,
    AUDIT_MASK_TYPES,
    ENCODERS,
    SELECTOR_NAMES,
    load_group_map,
    load_head_bundle,
    load_val_and_swap_features,
    report_dir_path,
)
from eval import (
    EvalFeatures,
    audit_metrics_from_probs,
    group_accuracies,
    worst_group_accuracy,
)


VAL_MASK_SELECTORS = frozenset(("audit", "audit_js", "swap"))


@dataclass
class ValidationContext:
    """Bundles validation features, swapped features, and environment annotations."""
    val: Dict[str, EvalFeatures]
    swap: Dict[str, EvalFeatures]
    orig_idx_by_rep: Dict[str, np.ndarray]
    env_labels: np.ndarray
    unique_envs: np.ndarray
    val_groups_by_rep: Dict[str, np.ndarray]


# Environment inference without group labels (EIIL / Ghaznavi et al. 2024)
def _binarize_environment_assignments(q_final: np.ndarray) -> np.ndarray:
    """Binarize continuous assignment probabilities q_final into two discrete environments."""
    e_hat = (q_final >= 0.5).astype(int)

    if len(np.unique(e_hat)) < 2:
        e_hat = (q_final > np.median(q_final)).astype(int)

    if len(np.unique(e_hat)) < 2 and len(q_final) >= 2:
        order = np.argsort(q_final, kind="stable")
        e_hat = np.zeros(len(q_final), dtype=int)
        e_hat[order[len(q_final) // 2 :]] = 1

    return e_hat


def infer_environments_eiil(
    reference_model: Any,
    val_feats: EvalFeatures,
    num_steps: int = C.EIIL_NUM_STEPS,
    lr: float = C.EIIL_LR,
    seed: int = C.EIIL_SEED,
) -> np.ndarray:
    """Infer environments e_hat on validation images without group labels via EIIL."""
    import torch

    features = val_feats.features
    y_true = val_feats.y

    logits = np.clip(reference_model.decision_function(features), -20.0, 20.0)
    probs = expit(logits)
    g = (probs - y_true) * logits

    torch.manual_seed(seed)
    gamma = torch.nn.Parameter(torch.randn(len(y_true), dtype=torch.float32) * 0.1)
    optimizer = torch.optim.Adam([gamma], lr=lr)
    g_tensor = torch.tensor(g, dtype=torch.float32)

    for _ in range(num_steps):
        optimizer.zero_grad()
        q = torch.sigmoid(gamma)
        g1 = (q * g_tensor).sum() / (q.sum() + 1e-6)
        g2 = ((1.0 - q) * g_tensor).sum() / ((1.0 - q).sum() + 1e-6)
        irm_penalty = g1**2 + g2**2

        loss = -irm_penalty
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        q_final = torch.sigmoid(gamma).cpu().numpy()

    return _binarize_environment_assignments(q_final)


# Validation, swap, and selection metric collection
def compute_val_acc(cand: Dict[str, Any], val_dict: Dict[str, EvalFeatures]) -> float:
    """Compute validation accuracy for candidate."""
    feats = val_dict[cand["config"].representation]
    preds = cand["model"].predict(feats.features)
    
    return float(accuracy_score(feats.y, preds))


def find_erm_candidate(candidates: List[Dict[str, Any]], val_dict: Dict[str, EvalFeatures]) -> Dict[str, Any]:
    """Find the best ERM (no augmentation, no balance) candidate by validation accuracy."""
    erm_indices = [
        i for i, c in enumerate(candidates)
        if c["config"].augmentation == "none" and c["config"].balance == "none"
    ] or list(range(len(candidates)))
    
    erm_idx = max(erm_indices, key=lambda i: (compute_val_acc(candidates[i], val_dict), -i))
    
    return candidates[erm_idx]


def compute_val_classification_metrics(
    y_val: np.ndarray,
    orig_preds: np.ndarray,
) -> Tuple[float, float, float, Dict[str, float]]:
    """Compute validation accuracy, balanced accuracy, worst-class accuracy, and per-class accuracies."""
    acc = float(accuracy_score(y_val, orig_preds))
    bal_acc = float(balanced_accuracy_score(y_val, orig_preds))
    class_accs = {
        str(int(c)): float(np.mean(orig_preds[y_val == c] == c))
        for c in np.unique(y_val)
    }
    wc_acc = float(min(class_accs.values())) if class_accs else 0.0
    
    return acc, bal_acc, wc_acc, class_accs


def evaluate_candidate_selection(
    cand: Dict[str, Any],
    idx: int,
    ctx: ValidationContext,
) -> Dict[str, Any]:
    """Compute all selection metrics for one candidate using single predict_proba calls."""
    rep = cand["config"].representation
    val_feats = ctx.val[rep]
    swap_feats = ctx.swap[rep]
    orig_idx = ctx.orig_idx_by_rep[rep]
    val_groups = ctx.val_groups_by_rep[rep]

    model = cand["model"]
    orig_probs = model.predict_proba(val_feats.features)
    swap_probs = model.predict_proba(swap_feats.features)
    orig_preds = model.classes_[orig_probs.argmax(axis=1)]
    swap_preds = model.classes_[swap_probs.argmax(axis=1)]

    acc, bal_acc, wc_acc, class_accs = compute_val_classification_metrics(val_feats.y, orig_preds)

    audit = audit_metrics_from_probs(
        orig_probs[orig_idx], swap_probs, probability_epsilon=C.PROBABILITY_EPSILON
    )
    
    acc_t_bal = float(balanced_accuracy_score(swap_feats.y, swap_preds))
    
    env_accs = {
        str(int(e)): float(np.mean(orig_preds[ctx.env_labels == e] == val_feats.y[ctx.env_labels == e]))
        for e in ctx.unique_envs
    }
    
    min_env_acc = min(env_accs.values()) if env_accs else 0.0
    grp_accs_v = group_accuracies(val_feats.y, orig_preds, val_groups)
    wga_v = worst_group_accuracy(grp_accs_v)

    return {
        "index": idx,
        "acc": acc,
        "bal_acc": bal_acc,
        "worst_class_acc": wc_acc,
        "class_accuracies": class_accs,
        "sflip": audit["sflip"],
        "sjs": audit["sjs"],
        "acc_t_bal": acc_t_bal,
        "min_env_acc": min_env_acc,
        "env_accuracies": env_accs,
        "wga_v": wga_v,
        "group_accuracies_v": grp_accs_v,
    }


def build_validation_context(
    encoder: str,
    candidates: List[Dict[str, Any]],
    val_split: str,
    audit_mask_type: str,
    representations: Tuple[str, ...],
    group_map: Dict[int, int],
) -> ValidationContext:
    """Load validation features and infer environments using the ERM reference candidate."""
    raw_val, raw_swap, orig_idx_by_rep = load_val_and_swap_features(
        encoder, val_split, audit_mask_type, representations
    )
    val_dict = {rep: EvalFeatures.from_dict(raw_val[rep]) for rep in representations}
    swap_dict = {rep: EvalFeatures.from_dict(raw_swap[rep]) for rep in representations}

    erm = find_erm_candidate(candidates, val_dict)
    env_labels = infer_environments_eiil(
        erm["model"],
        val_dict[erm["config"].representation],
        num_steps=C.EIIL_NUM_STEPS,
        lr=C.EIIL_LR,
        seed=C.EIIL_SEED,
    )
    unique_envs = np.unique(env_labels)

    val_groups_by_rep = {
        rep: np.array([group_map[int(i)] for i in feats.img_ids])
        for rep, feats in val_dict.items()
    }

    return ValidationContext(
        val=val_dict,
        swap=swap_dict,
        orig_idx_by_rep=orig_idx_by_rep,
        env_labels=env_labels,
        unique_envs=unique_envs,
        val_groups_by_rep=val_groups_by_rep,
    )


def collect_selection_metrics(
    candidates: List[Dict[str, Any]],
    ctx: ValidationContext,
) -> List[Dict[str, Any]]:
    """Collect all selection metrics across candidates using the prepared validation context."""
    return [
        evaluate_candidate_selection(cand=cand, idx=idx, ctx=ctx)
        for idx, cand in enumerate(candidates)
    ]


# Candidate selectors (fixed before any test_E1 / test_E2 evaluation)
def select_all(
    candidates: List[Dict[str, Any]],
    sel_metrics: List[Dict[str, Any]],
    delta: float = C.DELTA,
) -> Dict[str, Tuple[int, str, float]]:
    """Run primary audit selector, secondary S_JS selector, and all comparators."""
    n = len(candidates)
    best_bal = max(m["bal_acc"] for m in sel_metrics)
    feasible = [m["index"] for m in sel_metrics if m["bal_acc"] >= best_bal - delta]
    
    aug_indices = [
        i for i, c in enumerate(candidates) if c["config"].augmentation != "none"
    ] or list(range(n))

    choices = {
        "audit": ("sflip", min(feasible, key=lambda i: (sel_metrics[i]["sflip"], i))),
        "audit_js": ("sjs", min(feasible, key=lambda i: (sel_metrics[i]["sjs"], i))),
        "acc": ("acc", max(range(n), key=lambda i: (sel_metrics[i]["acc"], -i))),
        "bal": ("bal_acc", max(range(n), key=lambda i: (sel_metrics[i]["bal_acc"], -i))),
        "wc": ("worst_class_acc", max(range(n), key=lambda i: (sel_metrics[i]["worst_class_acc"], -i))),
        "swap": ("acc_t_bal", max(range(n), key=lambda i: (sel_metrics[i]["acc_t_bal"], -i))),
        "env": ("min_env_acc", max(range(n), key=lambda i: (sel_metrics[i]["min_env_acc"], -i))),
        "mask": ("bal_acc", max(aug_indices, key=lambda i: (sel_metrics[i]["bal_acc"], -i))),
        "wga": ("wga_v", max(range(n), key=lambda i: (sel_metrics[i]["wga_v"], -i))),
    }

    return {
        name: (idx, score_name, float(sel_metrics[idx][score_name]))
        for name, (score_name, idx) in choices.items()
    }


def compute_pool_mask_count(candidates: List[Dict[str, Any]]) -> int:
    """Count training object masks used to build the shared candidate pool."""
    if any(c["config"].augmentation != "none" for c in candidates):
        return int(sum(C.EXPECTED_COUNTS["train"]))

    return 0


def compute_selector_mask_counts(val_ctx: ValidationContext) -> Dict[str, int]:
    """Count validation object masks needed by each selector beyond the shared pool."""
    first_swap = next(iter(val_ctx.swap.values()))
    n_val_masks = int(len(np.unique(first_swap.img_ids)))

    return {
        name: (n_val_masks if name in VAL_MASK_SELECTORS else 0)
        for name in SELECTOR_NAMES
    }


def _build_candidate_rows(
    candidates: List[Dict[str, Any]],
    sel_metrics: List[Dict[str, Any]],
    config: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Build tabular per-candidate audit summary rows."""
    candidate_rows = []

    for cand, m in zip(candidates, sel_metrics):
        candidate_rows.append({
            "index": m["index"],
            **asdict(cand["config"]),
            "val_acc": m["acc"],
            "val_bal_acc": m["bal_acc"],
            "worst_class_acc": m["worst_class_acc"],
            "audit_sflip": m["sflip"],
            "audit_sjs": m["sjs"],
            "swap_acc_t_bal": m["acc_t_bal"],
            "min_env_acc": m["min_env_acc"],
            "val_split": config["val_split"],
            "audit_mask_type": config["audit_mask_type"],
        })

    return candidate_rows


def save_audit_reports(
    encoder: str,
    config: Dict[str, Any],
    candidates: List[Dict[str, Any]],
    sel_metrics: List[Dict[str, Any]],
    selections: Dict[str, Tuple[int, str, float]],
    mask_counts: Dict[str, int],
    pool_mask_count: int,
) -> Tuple[Path, Path]:
    """Persist per-candidate audit table and selector decisions JSON."""
    out_dir = report_dir_path(
        encoder=encoder,
        val_split=config["val_split"],
        audit_mask_type=config["audit_mask_type"],
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    candidates_path = out_dir / "candidates.csv"

    candidate_rows = _build_candidate_rows(candidates, sel_metrics, config)
    pd.DataFrame(candidate_rows).to_csv(candidates_path, index=False)

    selections_payload = {
        "config": config,
        "pool_mask_count": int(pool_mask_count),
        "selections": {
            s_name: {
                "selected_index": int(sel_idx),
                "score_name": score_name,
                "score_value": float(score_value),
                "val_bal_acc": float(sel_metrics[sel_idx]["bal_acc"]),
                "mask_count": int(mask_counts[s_name]),
                "candidate": asdict(candidates[sel_idx]["config"]),
            }
            for s_name, (sel_idx, score_name, score_value) in selections.items()
        },
    }
    
    selections_path = out_dir / "selections.json"
    write_json(selections_payload, selections_path)

    return candidates_path, selections_path


def run_audit(
    encoder: str,
    val_split: str = C.AUDIT_SPLIT,
    audit_mask_type: str = C.AUDIT_MASK_TYPE,
) -> Dict[str, Any]:
    candidates = load_head_bundle(encoder, pool=C.AUDIT_CANDIDATE_POOL)
    representations = tuple(dict.fromkeys(c["config"].representation for c in candidates))
    group_map = load_group_map()

    val_ctx = build_validation_context(
        encoder=encoder,
        candidates=candidates,
        val_split=val_split,
        audit_mask_type=audit_mask_type,
        representations=representations,
        group_map=group_map,
    )
    sel_metrics = collect_selection_metrics(candidates=candidates, ctx=val_ctx)
    selections = select_all(candidates=candidates, sel_metrics=sel_metrics, delta=C.DELTA)
    mask_counts = compute_selector_mask_counts(val_ctx)
    pool_mask_count = compute_pool_mask_count(candidates)

    config = {
        "val_split": val_split,
        "audit_mask_type": audit_mask_type,
    }

    save_audit_reports(
        encoder=encoder,
        config=config,
        candidates=candidates,
        sel_metrics=sel_metrics,
        selections=selections,
        mask_counts=mask_counts,
        pool_mask_count=pool_mask_count,
    )

    return {
        "config": config,
        "candidates": candidates,
        "val_ctx": val_ctx,
        "sel_metrics": sel_metrics,
        "selections": selections,
        "mask_counts": mask_counts,
        "pool_mask_count": pool_mask_count,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--encoder", choices=ENCODERS, required=True)
    parser.add_argument("--val-split", choices=VAL_SPLITS, default=C.AUDIT_SPLIT)
    parser.add_argument("--audit-mask-type", choices=AUDIT_MASK_TYPES, default=C.AUDIT_MASK_TYPE)
    args = parser.parse_args()

    run_audit(
        encoder=args.encoder,
        val_split=args.val_split,
        audit_mask_type=args.audit_mask_type,
    )


if __name__ == "__main__":
    main()
