import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

import config as C
from wbcommon import write_json
from dataset import (
    VAL_SPLITS,
    AUDIT_MASK_TYPES,
    ENCODERS,
    SELECTOR_NAMES,
    load_eval_features,
    load_group_map,
    load_head_bundle,
    load_selection_mask_counts,
    load_selections,
    report_dir_path,
)
from eval import EvalFeatures, evaluate_on_split


@dataclass
class HeldOutContext:
    """Bundles held-out evaluation splits and group annotations for test_E1 and test_E2."""
    e1: Dict[str, EvalFeatures]
    e2: Dict[str, EvalFeatures]
    e1_groups_by_rep: Dict[str, np.ndarray]
    e2_groups_by_rep: Dict[str, np.ndarray]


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
            heldout.e1[cand["config"].representation],
            heldout.e1_groups_by_rep[cand["config"].representation],
        )
        for cand in candidates
    ]

    f_star_idx = max(range(len(candidates)), key=lambda i: (e1_results[i]["wga"], -i))

    return f_star_idx, candidates[f_star_idx], e1_results


def evaluate_selector_outcomes(
    candidates: List[Dict[str, Any]],
    selections: Dict[str, Tuple[int, str, float]],
    val_bal_acc_by_sel: Dict[str, float],
    mask_counts: Dict[str, int],
    heldout: HeldOutContext,
    f_star_idx: int,
    f_star: Dict[str, Any],
    e1_results: List[Dict[str, Any]],
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], Dict[str, Any]]:
    """Evaluate reference and selected candidates on test_E2, computing regret and bootstrap CIs."""
    e2_eval_cache: Dict[int, Dict[str, Any]] = {}

    def get_e2_eval(cand_idx: int) -> Dict[str, Any]:
        if cand_idx not in e2_eval_cache:
            cand = candidates[cand_idx]
            rep = cand["config"].representation
            e2_eval_cache[cand_idx] = evaluate_on_split(
                cand, heldout.e2[rep], heldout.e2_groups_by_rep[rep]
            )

        return e2_eval_cache[cand_idx]

    ref_e2 = get_e2_eval(f_star_idx)

    ref_summary = {
        "index": int(f_star_idx),
        **asdict(f_star["config"]),
        "wga_e1": e1_results[f_star_idx]["wga"],
        "wga_e2": ref_e2["wga"],
        "group_accuracies_e1": e1_results[f_star_idx]["group_accuracies"],
        "group_accuracies_e2": ref_e2["group_accuracies"],
    }

    selector_results = []

    for s_name in SELECTOR_NAMES:
        sel_idx, score_name, score_value = selections[s_name]
        cand = candidates[sel_idx]
        rep = cand["config"].representation
        sel_e2 = get_e2_eval(sel_idx)
        regret = float(ref_e2["wga"] - sel_e2["wga"])

        boots = bootstrap_regret(
            correct_ref=ref_e2["correct"],
            correct_sel=sel_e2["correct"],
            groups=heldout.e2_groups_by_rep[rep],
            n_bootstraps=C.BOOTSTRAP_ROUNDS,
            ci=C.CONFIDENCE_LEVEL,
            seed=C.BOOTSTRAP_SEED,
        )

        selector_results.append({
            "selector": s_name,
            "selected_index": int(sel_idx),
            **asdict(cand["config"]),
            "score_name": score_name,
            "score_value": score_value,
            "val_bal_acc": float(val_bal_acc_by_sel.get(s_name, 0.0)),
            "mask_count": int(mask_counts[s_name]),
            "wga_e2": sel_e2["wga"],
            "group_accuracies_e2": sel_e2["group_accuracies"],
            "regret": regret,
            **boots,
        })

    return ref_summary, selector_results, ref_e2


def save_heldout_reports(
    encoder: str,
    config: Dict[str, Any],
    pool_mask_count: int,
    ref_summary: Dict[str, Any],
    selector_results: List[Dict[str, Any]],
) -> Tuple[Path, Path]:
    """Persist selector regret table and evaluation summary JSON."""
    out_dir = report_dir_path(
        encoder=encoder,
        val_split=config["val_split"],
        audit_mask_type=config["audit_mask_type"],
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    regret_path = out_dir / "selector_regret.csv"
    pd.DataFrame(selector_results).to_csv(regret_path, index=False)

    summary_payload = {
        **config,
        "pool_mask_count": int(pool_mask_count),
        "reference_candidate": ref_summary,
        "selectors": selector_results,
    }

    summary_path = out_dir / "eval_summary.json"
    write_json(summary_payload, summary_path)

    return regret_path, summary_path


def run_heldout_eval(
    encoder: str,
    val_split: str = C.AUDIT_SPLIT,
    audit_mask_type: str = C.AUDIT_MASK_TYPE,
) -> Dict[str, Any]:
    candidates = load_head_bundle(encoder, pool=C.AUDIT_CANDIDATE_POOL)
    selections, val_bal_acc_by_sel = load_selections(
        encoder=encoder, val_split=val_split, audit_mask_type=audit_mask_type
    )
    mask_counts, pool_mask_count = load_selection_mask_counts(
        encoder=encoder, val_split=val_split, audit_mask_type=audit_mask_type
    )

    representations = tuple(dict.fromkeys(c["config"].representation for c in candidates))
    group_map = load_group_map()

    heldout = build_heldout_context(
        encoder=encoder,
        representations=representations,
        group_map=group_map,
    )
    f_star_idx, f_star, e1_results = find_reference_candidate(candidates=candidates, heldout=heldout)

    ref_summary, selector_results, ref_e2 = evaluate_selector_outcomes(
        candidates=candidates,
        selections=selections,
        val_bal_acc_by_sel=val_bal_acc_by_sel,
        mask_counts=mask_counts,
        heldout=heldout,
        f_star_idx=f_star_idx,
        f_star=f_star,
        e1_results=e1_results,
    )

    config = {
        "val_split": val_split,
        "audit_mask_type": audit_mask_type,
    }

    save_heldout_reports(
        encoder=encoder,
        config=config,
        pool_mask_count=pool_mask_count,
        ref_summary=ref_summary,
        selector_results=selector_results,
    )

    return {
        "config": config,
        "pool_mask_count": int(pool_mask_count),
        "reference_candidate": ref_summary,
        "selectors": selector_results,
        "ref_e2": ref_e2,
        "heldout": heldout,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--encoder", choices=ENCODERS, required=True)
    parser.add_argument("--val-split", choices=VAL_SPLITS, default=C.AUDIT_SPLIT)
    parser.add_argument("--audit-mask-type", choices=AUDIT_MASK_TYPES, default=C.AUDIT_MASK_TYPE)
    args = parser.parse_args()

    run_heldout_eval(
        encoder=args.encoder,
        val_split=args.val_split,
        audit_mask_type=args.audit_mask_type,
    )


if __name__ == "__main__":
    main()
