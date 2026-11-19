import argparse
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.special import expit, rel_entr, softmax
from sklearn.metrics import accuracy_score, balanced_accuracy_score, zero_one_loss

import config as C
from wbcommon import write_json
from dataset import (
    VAL_SPLITS,
    AUDIT_MASK_TYPES,
    ENCODERS,
    SELECTOR_NAMES,
    candidate_meta,
    load_eval_features,
    load_group_map,
    load_head_bundle,
    load_val_and_swap_features,
)
from eval import group_accuracies, worst_group_accuracy

# Data structures
@dataclass
class EvalFeatures:
    """Features, true labels, and image IDs for one split & representation."""
    features: np.ndarray
    y: np.ndarray
    img_ids: np.ndarray

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EvalFeatures":
        return cls(
            features=data["probe_features"],
            y=data["y"].astype(int),
            img_ids=data["img_ids"],
        )


@dataclass
class ValidationContext:
    """Bundles validation features, swapped features, and environment annotations."""
    val: Dict[str, EvalFeatures]
    swap: Dict[str, EvalFeatures]
    orig_idx_by_rep: Dict[str, np.ndarray]
    env_labels: np.ndarray
    unique_envs: np.ndarray
    val_groups_by_rep: Dict[str, np.ndarray]


@dataclass
class HeldOutContext:
    """Bundles held-out evaluation splits and group annotations for test_E1 and test_E2."""
    e1: Dict[str, EvalFeatures]
    e2: Dict[str, EvalFeatures]
    e1_groups_by_rep: Dict[str, np.ndarray]
    e2_groups_by_rep: Dict[str, np.ndarray]


# Audit sensitivity and temperature scaling
def _scaled_logits_to_probs(logits: np.ndarray, tau: float) -> np.ndarray:
    """Convert raw logits scaled by temperature tau > 0 into class probabilities."""
    scaled = np.asarray(logits, dtype=np.float64) / float(tau)
    
    if scaled.ndim == 1:
        p1 = expit(scaled)
        return np.stack([1.0 - p1, p1], axis=1)
    
    return softmax(scaled, axis=1)


def audit_metrics_from_probs(
    orig_probs_for_swaps: np.ndarray,
    swapped_probs: np.ndarray,
    probability_epsilon: float = C.PROBABILITY_EPSILON,
    orig_labels: Optional[np.ndarray] = None,
    swapped_labels: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Compute S_flip and S_JS from aligned original and swapped probability matrices."""
    if orig_labels is None:
        orig_labels = orig_probs_for_swaps.argmax(axis=1)
        
    if swapped_labels is None:
        swapped_labels = swapped_probs.argmax(axis=1)
        
    sflip = float(zero_one_loss(orig_labels, swapped_labels))

    orig_safe = np.clip(orig_probs_for_swaps, probability_epsilon, 1.0)
    swap_safe = np.clip(swapped_probs, probability_epsilon, 1.0)
    orig_safe /= orig_safe.sum(axis=1, keepdims=True)
    swap_safe /= swap_safe.sum(axis=1, keepdims=True)

    # Jensen-Shannon divergence (base 2): JS(p, q) = 0.5 * KL(p || m) + 0.5 * KL(q || m)
    # Clip to zero to avoid negative values from floating-point roundoff when p ≈ q.
    midpoint = (orig_safe + swap_safe) / 2.0
    kl_orig = np.sum(rel_entr(orig_safe, midpoint), axis=1)
    kl_swap = np.sum(rel_entr(swap_safe, midpoint), axis=1)
    js = np.maximum((kl_orig + kl_swap) / (2.0 * np.log(2.0)), 0.0)
    
    return {"sflip": sflip, "sjs": float(np.mean(js))}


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
        
        orig_probs = _scaled_logits_to_probs(orig_logits, tau)
        swap_probs = _scaled_logits_to_probs(swap_logits, tau)
        metrics = audit_metrics_from_probs(
            orig_probs,
            swap_probs,
            probability_epsilon=probability_epsilon,
            orig_labels=orig_labels,
            swapped_labels=swap_labels,
        )
        records.append({"tau": float(tau), "sflip": metrics["sflip"], "sjs": metrics["sjs"]})
    
    return records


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

        entropy = -(q * torch.log(q + 1e-8) + (1.0 - q) * torch.log(1.0 - q + 1e-8)).mean()
        loss = -irm_penalty - 0.1 * entropy
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        q_final = torch.sigmoid(gamma).cpu().numpy()
        
    return _binarize_environment_assignments(q_final)


# Validation, swap, and selection metric collection
def compute_val_acc(cand: Dict[str, Any], val_dict: Dict[str, EvalFeatures]) -> float:
    """Compute validation accuracy for candidate."""
    feats = val_dict[cand["representation"]]
    preds = cand["model"].predict(feats.features)
    return float(accuracy_score(feats.y, preds))


def find_erm_candidate(candidates: List[Dict[str, Any]], val_dict: Dict[str, EvalFeatures]) -> Dict[str, Any]:
    """Find the best ERM (no augmentation, no balance) candidate by validation accuracy."""
    erm_indices = [
        i for i, c in enumerate(candidates)
        if c.get("augmentation") == "none" and c.get("balance") == "none"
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
    rep = cand["representation"]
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
        val_dict[erm["representation"]],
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
        i for i, c in enumerate(candidates) if c.get("augmentation", "none") != "none"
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


# Held-out E1 / E2 outcome evaluation and stratified bootstrap
def evaluate_on_split(
    candidate: Dict[str, Any],
    features: EvalFeatures,
    groups: np.ndarray,
) -> Dict[str, Any]:
    """Evaluate a candidate on a held-out evaluation split with precomputed groups."""
    preds = candidate["model"].predict(features.features)
    grps = group_accuracies(features.y, preds, groups)
    wga = worst_group_accuracy(grps)
    correct = (preds == features.y).astype(float)
    return {"wga": wga, "group_accuracies": grps, "correct": correct}


def bootstrap_regret(
    correct_ref: np.ndarray,
    correct_sel: np.ndarray,
    groups: np.ndarray,
    n_bootstraps: int = C.BOOTSTRAP_ROUNDS,
    ci: float = C.CONFIDENCE_LEVEL,
    seed: int = C.BOOTSTRAP_SEED,
) -> Dict[str, float]:
    """Perform vectorized paired stratified bootstrap resampling within groups of E2."""
    rng = np.random.default_rng(seed)
    unique_groups = np.unique(groups)
    group_indices = [np.where(groups == g)[0] for g in unique_groups]

    resampled_indices = [
        rng.choice(idx, size=(n_bootstraps, len(idx)), replace=True)
        for idx in group_indices
    ]

    wga_ref_boots = np.minimum.reduce([
        correct_ref[resampled_indices[i]].mean(axis=1)
        for i in range(len(unique_groups))
    ])
    
    wga_sel_boots = np.minimum.reduce([
        correct_sel[resampled_indices[i]].mean(axis=1)
        for i in range(len(unique_groups))
    ])
    
    regret_boots = wga_ref_boots - wga_sel_boots

    alpha = 1.0 - ci
    lower_pct = (alpha / 2.0) * 100.0
    upper_pct = (1.0 - alpha / 2.0) * 100.0

    return {
        "regret_boot_mean": float(np.mean(regret_boots)),
        "regret_se": float(np.std(regret_boots, ddof=1)),
        "ci_lower": float(np.percentile(regret_boots, lower_pct)),
        "ci_upper": float(np.percentile(regret_boots, upper_pct)),
        "wga_sel_boot_mean": float(np.mean(wga_sel_boots)),
        "wga_sel_se": float(np.std(wga_sel_boots, ddof=1)),
        "wga_sel_ci_lower": float(np.percentile(wga_sel_boots, lower_pct)),
        "wga_sel_ci_upper": float(np.percentile(wga_sel_boots, upper_pct)),
    }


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


def build_heldout_context(
    encoder: str,
    representations: Tuple[str, ...],
    group_map: Dict[int, int],
) -> HeldOutContext:
    """Load test_E1 and test_E2 evaluation splits and precompute group mappings."""
    raw_eval = load_eval_features(encoder, ("test_E1", "test_E2"), representations=representations)
    e1_dict = {rep: EvalFeatures.from_dict(raw_eval["test_E1"][rep]) for rep in representations}
    e2_dict = {rep: EvalFeatures.from_dict(raw_eval["test_E2"][rep]) for rep in representations}

    e1_groups = {
        rep: np.array([group_map[int(i)] for i in feats.img_ids])
        for rep, feats in e1_dict.items()
    }
    
    e2_groups = {
        rep: np.array([group_map[int(i)] for i in feats.img_ids])
        for rep, feats in e2_dict.items()
    }
    
    return HeldOutContext(
        e1=e1_dict,
        e2=e2_dict,
        e1_groups_by_rep=e1_groups,
        e2_groups_by_rep=e2_groups,
    )


def find_reference_candidate(
    candidates: List[Dict[str, Any]],
    heldout: HeldOutContext,
) -> Tuple[int, Dict[str, Any], List[Dict[str, Any]]]:
    """Evaluate all candidates on test_E1 to select the oracle reference candidate f*."""
    e1_results = [
        evaluate_on_split(
            cand,
            heldout.e1[cand["representation"]],
            heldout.e1_groups_by_rep[cand["representation"]],
        )
        for cand in candidates
    ]
    
    f_star_idx = max(range(len(candidates)), key=lambda i: (e1_results[i]["wga"], -i))
    
    return f_star_idx, candidates[f_star_idx], e1_results


def evaluate_selector_outcomes(
    candidates: List[Dict[str, Any]],
    selections: Dict[str, Tuple[int, str, float]],
    sel_metrics: List[Dict[str, Any]],
    heldout: HeldOutContext,
    f_star_idx: int,
    f_star: Dict[str, Any],
    e1_results: List[Dict[str, Any]],
    n_bootstraps: int = C.BOOTSTRAP_ROUNDS,
    ci: float = C.CONFIDENCE_LEVEL,
    boot_seed: int = C.BOOTSTRAP_SEED,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], Dict[str, Any]]:
    """Evaluate reference and selected candidates on test_E2, computing regret and bootstrap CIs."""
    e2_eval_cache: Dict[int, Dict[str, Any]] = {}

    def get_e2_eval(cand_idx: int) -> Dict[str, Any]:
        if cand_idx not in e2_eval_cache:
            cand = candidates[cand_idx]
            rep = cand["representation"]
            e2_eval_cache[cand_idx] = evaluate_on_split(
                cand, heldout.e2[rep], heldout.e2_groups_by_rep[rep]
            )
            
        return e2_eval_cache[cand_idx]

    ref_e2 = get_e2_eval(f_star_idx)
    
    ref_summary = {
        "index": int(f_star_idx),
        **candidate_meta(f_star),
        "wga_e1": e1_results[f_star_idx]["wga"],
        "wga_e2": ref_e2["wga"],
        "group_accuracies_e1": e1_results[f_star_idx]["group_accuracies"],
        "group_accuracies_e2": ref_e2["group_accuracies"],
    }

    selector_results = []
    
    for s_name in SELECTOR_NAMES:
        sel_idx, score_name, score_value = selections[s_name]
        cand = candidates[sel_idx]
        rep = cand["representation"]
        sel_e2 = get_e2_eval(sel_idx)
        regret = float(ref_e2["wga"] - sel_e2["wga"])
        
        boots = bootstrap_regret(
            correct_ref=ref_e2["correct"],
            correct_sel=sel_e2["correct"],
            groups=heldout.e2_groups_by_rep[rep],
            n_bootstraps=n_bootstraps,
            ci=ci,
            seed=boot_seed,
        )
        
        selector_results.append({
            "selector": s_name,
            "selected_index": int(sel_idx),
            **candidate_meta(cand),
            "score_name": score_name,
            "score_value": score_value,
            "val_bal_acc": float(sel_metrics[sel_idx]["bal_acc"]),
            "wga_e2": sel_e2["wga"],
            "group_accuracies_e2": sel_e2["group_accuracies"],
            "regret": regret,
            **boots,
        })

    return ref_summary, selector_results, ref_e2


def evaluate_controls(
    audit_candidate: Dict[str, Any],
    base_rep: str,
    val_ctx: ValidationContext,
    heldout: HeldOutContext,
    wga_e2_ref: float,
) -> Dict[str, Any]:
    """Evaluate constant predictor and temperature scaling control experiments."""
    audit_rep = audit_candidate["representation"]
    
    return {
        "constant_predictor": evaluate_constant_predictor_control(
            wga_e2_ref=wga_e2_ref,
            e2_feats=heldout.e2[base_rep],
            e2_groups=heldout.e2_groups_by_rep[base_rep],
            val_feats=val_ctx.val[base_rep],
            swap_feats=val_ctx.swap[base_rep],
        ),
        "temperature_scaling": evaluate_temperature_control(
            model=audit_candidate["model"],
            orig=val_ctx.val[audit_rep],
            swap=val_ctx.swap[audit_rep],
            orig_idx=val_ctx.orig_idx_by_rep[audit_rep],
            temperatures=C.TEMPERATURES,
            probability_epsilon=C.PROBABILITY_EPSILON,
        ),
    }


# Reporting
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
            **candidate_meta(cand),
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


def save_reports(
    config: Dict[str, Any],
    candidates: List[Dict[str, Any]],
    sel_metrics: List[Dict[str, Any]],
    summary: Dict[str, Any],
    selector_results: List[Dict[str, Any]],
) -> None:
    """Persist per-candidate audit table, selector regret CSV, and outcome JSON."""
    encoder = config["encoder"]
    out_dir = C.LINEAR_PROBE_REPORT_DIR / encoder
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{config['val_split']}_{config['audit_mask_type']}"

    candidate_rows = _build_candidate_rows(candidates, sel_metrics, config)
    pd.DataFrame(candidate_rows).to_csv(out_dir / f"{stem}_candidates.csv", index=False)
    pd.DataFrame(selector_results).to_csv(out_dir / f"{stem}_selector_regret.csv", index=False)
    write_json(summary, out_dir / f"{stem}_summary.json")


# End-to-end audit + outcome evaluation orchestrator
def run_audit_and_outcome(
    encoder: str,
    val_split: str = C.AUDIT_SPLIT,
    audit_mask_type: str = C.AUDIT_MASK_TYPE,
    pool: Optional[str] = C.AUDIT_CANDIDATE_POOL,
    delta: float = C.DELTA,
    eval_seed: Optional[int] = None,
    n_bootstraps: int = C.BOOTSTRAP_ROUNDS,
    ci: float = C.CONFIDENCE_LEVEL,
) -> Dict[str, Any]:
    """Run validation auditing, candidate selection, and held-out E1/E2 outcome evaluation."""
    candidates = load_head_bundle(encoder, pool=pool)
    representations = tuple(dict.fromkeys(c["representation"] for c in candidates))
    group_map = load_group_map()

    # Validation & swap auditing and selector decisions
    val_ctx = build_validation_context(
        encoder=encoder,
        candidates=candidates,
        val_split=val_split,
        audit_mask_type=audit_mask_type,
        representations=representations,
        group_map=group_map,
    )
    sel_metrics = collect_selection_metrics(candidates=candidates, ctx=val_ctx)
    selections = select_all(candidates=candidates, sel_metrics=sel_metrics, delta=delta)

    # E1 / E2 outcome evaluation
    heldout = build_heldout_context(
        encoder=encoder,
        representations=representations,
        group_map=group_map,
    )
    f_star_idx, f_star, e1_results = find_reference_candidate(candidates=candidates, heldout=heldout)

    boot_seed = eval_seed if eval_seed is not None else C.BOOTSTRAP_SEED
    ref_summary, selector_results, ref_e2 = evaluate_selector_outcomes(
        candidates=candidates,
        selections=selections,
        sel_metrics=sel_metrics,
        heldout=heldout,
        f_star_idx=f_star_idx,
        f_star=f_star,
        e1_results=e1_results,
        n_bootstraps=n_bootstraps,
        ci=ci,
        boot_seed=boot_seed,
    )

    # Controls
    audit_cand = candidates[selections["audit"][0]]
    controls = evaluate_controls(
        audit_candidate=audit_cand,
        base_rep=representations[0],
        val_ctx=val_ctx,
        heldout=heldout,
        wga_e2_ref=ref_e2["wga"],
    )

    config = {
        "encoder": encoder,
        "val_split": val_split,
        "audit_mask_type": audit_mask_type,
        "pool": pool,
        "delta": float(delta),
    }
    summary = {
        **config,
        "reference_candidate": ref_summary,
        "selectors": selector_results,
        "controls": controls,
    }
    save_reports(
        config=config,
        candidates=candidates,
        sel_metrics=sel_metrics,
        summary=summary,
        selector_results=selector_results,
    )
    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Run validation auditing, candidate selection, and held-out outcome evaluation."
    )
    parser.add_argument("--encoder", choices=ENCODERS, required=True)
    parser.add_argument("--val-split", choices=VAL_SPLITS, default=C.AUDIT_SPLIT)
    parser.add_argument("--audit-mask-type", choices=AUDIT_MASK_TYPES, default=C.AUDIT_MASK_TYPE)
    parser.add_argument("--pool", default=C.AUDIT_CANDIDATE_POOL)
    args = parser.parse_args()

    run_audit_and_outcome(
        encoder=args.encoder,
        val_split=args.val_split,
        audit_mask_type=args.audit_mask_type,
        pool=args.pool,
    )


if __name__ == "__main__":
    main()
