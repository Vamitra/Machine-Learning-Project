from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np
from scipy.special import expit, rel_entr, softmax
from sklearn.metrics import accuracy_score, zero_one_loss

import config as C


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


def group_accuracies(y_true, predictions, groups) -> Dict[str, float]:
    y_true = np.asarray(y_true)
    predictions = np.asarray(predictions)
    groups = np.asarray(groups)

    return {
        str(int(g)): float(accuracy_score(y_true[groups == g], predictions[groups == g]))
        for g in sorted(np.unique(groups))
    }


def worst_group_accuracy(group_scores: Dict[str, float]) -> float:
    return min(group_scores.values())


def gate_passes(
    wga_range: float,
    near_best: int,
    min_acc_spread: float = C.MIN_ACC_SPREAD,
    min_near_best: int = C.MIN_NEAR_BEST,
) -> bool:
    """Check whether design-split WGA diversity and coverage criteria were satisfied."""
    return (
        wga_range >= min_acc_spread
        and near_best >= min_near_best
    )


def scaled_logits_to_probs(logits: np.ndarray, tau: float) -> np.ndarray:
    """Convert raw logits scaled by temperature tau > 0 into class probabilities."""
    scaled = np.asarray(logits, dtype=np.float64) / tau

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

def class_balanced_flip_rate(
    orig_labels: np.ndarray,
    swapped_labels: np.ndarray,
    y_true: np.ndarray,
) -> float:
    """Compute S_flip separately within each true class, then average the per-class rates."""
    flips = np.asarray(orig_labels) != np.asarray(swapped_labels)
    y_true = np.asarray(y_true)

    return float(np.mean([flips[y_true == c].mean() for c in np.unique(y_true)]))


def evaluate_on_split(
    candidate: Dict[str, Any],
    features: EvalFeatures,
    groups: np.ndarray,
) -> Dict[str, Any]:
    """Evaluate a candidate on an evaluation split with precomputed groups."""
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
