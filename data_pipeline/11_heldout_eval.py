import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

import config as C
from wbcommon import write_json
from dataset import (
    AUDIT_MASK_TYPES,
    AUDIT_SELECTOR_NAMES,
    COMPARATOR_NAMES,
    ENCODERS,
    VAL_SPLITS,
    load_candidate_audit_metrics,
    load_eval_features,
    load_group_map,
    load_head_bundle,
    load_selection_mask_counts,
    load_selections,
    report_dir_path,
)
from eval import EvalFeatures, bootstrap_regret, evaluate_on_split


@dataclass
class HeldOutContext:
    """Bundles held-out evaluation splits and group annotations for test_E1 and test_E2."""
    e1: Dict[str, EvalFeatures]
    e2: Dict[str, EvalFeatures]
    e1_groups_by_rep: Dict[str, np.ndarray]
    e2_groups_by_rep: Dict[str, np.ndarray]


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


def evaluate_audit_vs_comparators(
    candidates: List[Dict[str, Any]],
    selections: Dict[str, Tuple[int, str, float]],
    heldout: HeldOutContext,
    e2_eval_cache: Dict[int, Dict[str, Any]],
) -> Dict[str, Dict[str, Any]]:
    """Compare each audit selector against every comparator on test_E2."""
    audit_vs_comparators: Dict[str, Dict[str, Any]] = {}

    for audit_name in AUDIT_SELECTOR_NAMES:
        audit_idx = selections[audit_name][0]
        audit_rep = candidates[audit_idx]["config"].representation
        audit_e2 = e2_eval_cache[audit_idx]
        e2_groups = heldout.e2_groups_by_rep[audit_rep]
        comparators: Dict[str, Dict[str, Any]] = {}

        for comp_name in COMPARATOR_NAMES:
            comp_idx = selections[comp_name][0]
            comp_e2 = e2_eval_cache[comp_idx]
            regret_diff = float(comp_e2["wga"] - audit_e2["wga"])

            boots = bootstrap_regret(
                correct_ref=comp_e2["correct"],
                correct_sel=audit_e2["correct"],
                groups=e2_groups,
                n_bootstraps=C.BOOTSTRAP_ROUNDS,
                ci=C.CONFIDENCE_LEVEL,
                seed=C.BOOTSTRAP_SEED,
            )

            comparators[comp_name] = {
                "comparator_head_index": int(comp_idx),
                "regret_diff": regret_diff,
                "regret_diff_boot_mean": boots["regret_boot_mean"],
                "regret_diff_se": boots["regret_se"],
                "ci_lower": boots["ci_lower"],
                "ci_upper": boots["ci_upper"],
            }

        audit_vs_comparators[audit_name] = {
            "audit_head_index": int(audit_idx),
            "comparators": comparators,
        }

    return audit_vs_comparators


def _get_e2_eval(
    cand_idx: int,
    candidates: List[Dict[str, Any]],
    heldout: HeldOutContext,
    e2_eval_cache: Dict[int, Dict[str, Any]],
) -> Dict[str, Any]:
    """Evaluate a candidate on test_E2 with in-memory caching."""
    if cand_idx not in e2_eval_cache:
        cand = candidates[cand_idx]
        rep = cand["config"].representation
        e2_eval_cache[cand_idx] = evaluate_on_split(
            cand, heldout.e2[rep], heldout.e2_groups_by_rep[rep]
        )

    return e2_eval_cache[cand_idx]


def _evaluate_selected_candidate(
    sel_idx: int,
    score_name: str,
    score_value: float,
    val_bal_acc: float,
    mask_count: int,
    candidates: List[Dict[str, Any]],
    heldout: HeldOutContext,
    ref_e2: Dict[str, Any],
    e2_eval_cache: Dict[int, Dict[str, Any]],
) -> Dict[str, Any]:
    """Evaluate a single selected candidate on test_E2 with regret and bootstrap CIs."""
    cand = candidates[sel_idx]
    rep = cand["config"].representation
    sel_e2 = _get_e2_eval(sel_idx, candidates, heldout, e2_eval_cache)
    regret = float(ref_e2["wga"] - sel_e2["wga"])

    boots = bootstrap_regret(
        correct_ref=ref_e2["correct"],
        correct_sel=sel_e2["correct"],
        groups=heldout.e2_groups_by_rep[rep],
        n_bootstraps=C.BOOTSTRAP_ROUNDS,
        ci=C.CONFIDENCE_LEVEL,
        seed=C.BOOTSTRAP_SEED,
    )

    return {
        "selected_head_index": int(sel_idx),
        "config": asdict(cand["config"]),
        "score_name": score_name,
        "score_value": float(score_value),
        "val_bal_acc": float(val_bal_acc),
        "mask_count": int(mask_count),
        "wga_e2": sel_e2["wga"],
        "group_accuracies_e2": sel_e2["group_accuracies"],
        "regret": regret,
        **boots,
    }


def select_audit_for_delta(
    candidate_metrics: List[Dict[str, Any]],
    delta: float,
) -> Tuple[int, Dict[str, Tuple[int, str, float]]]:
    """Compute feasible set F_delta and select audit and audit_js heads for a given delta."""
    if delta < 0:
        raise ValueError(f"Delta must be non-negative, got {delta}")

    best_bal = max(m["val_bal_acc"] for m in candidate_metrics)
    feasible = [m["index"] for m in candidate_metrics if m["val_bal_acc"] >= best_bal - delta]
    by_index = {m["index"]: m for m in candidate_metrics}

    audit_idx = min(feasible, key=lambda i: (by_index[i]["audit_sflip"], i))
    audit_js_idx = min(feasible, key=lambda i: (by_index[i]["audit_sjs"], i))

    audit_selections = {
        "audit": (audit_idx, "sflip", float(by_index[audit_idx]["audit_sflip"])),
        "audit_js": (audit_js_idx, "sjs", float(by_index[audit_js_idx]["audit_sjs"])),
    }

    return len(feasible), audit_selections


def evaluate_delta_sensitivity(
    candidates: List[Dict[str, Any]],
    candidate_metrics: List[Dict[str, Any]],
    selections: Dict[str, Tuple[int, str, float]],
    mask_counts: Dict[str, int],
    heldout: HeldOutContext,
    ref_e2: Dict[str, Any],
    e2_eval_cache: Dict[int, Dict[str, Any]],
    deltas: Tuple[float, ...] = C.DELTAS,
) -> Dict[str, Dict[str, Any]]:
    """Evaluate audit and audit_js across delta values, including comparator diffs on test_E2."""
    by_index = {m["index"]: m for m in candidate_metrics}
    delta_results: Dict[str, Dict[str, Any]] = {}

    for delta in deltas:
        feasible_count, audit_selections = select_audit_for_delta(candidate_metrics, delta)

        delta_selector_results = {
            s_name: _evaluate_selected_candidate(
                sel_idx=sel_idx,
                score_name=score_name,
                score_value=score_value,
                val_bal_acc=by_index[sel_idx]["val_bal_acc"],
                mask_count=mask_counts[s_name],
                candidates=candidates,
                heldout=heldout,
                ref_e2=ref_e2,
                e2_eval_cache=e2_eval_cache,
            )
            for s_name, (sel_idx, score_name, score_value) in audit_selections.items()
        }

        delta_selections = {**selections, **audit_selections}
        audit_vs_comparators = evaluate_audit_vs_comparators(
            candidates=candidates,
            selections=delta_selections,
            heldout=heldout,
            e2_eval_cache=e2_eval_cache,
        )

        delta_results[str(float(delta))] = {
            "feasible_count": int(feasible_count),
            "selectors": delta_selector_results,
            "audit_vs_comparators": audit_vs_comparators,
        }

    return delta_results


def evaluate_comparator_outcomes(
    candidates: List[Dict[str, Any]],
    selections: Dict[str, Tuple[int, str, float]],
    val_bal_acc_by_sel: Dict[str, float],
    mask_counts: Dict[str, int],
    heldout: HeldOutContext,
    f_star_idx: int,
    f_star: Dict[str, Any],
    e1_results: List[Dict[str, Any]],
    e2_eval_cache: Dict[int, Dict[str, Any]],
) -> Tuple[Dict[str, Any], Dict[str, Dict[str, Any]], Dict[str, Any]]:
    """Evaluate reference candidate and delta-independent comparators on test_E2."""
    ref_e2 = _get_e2_eval(f_star_idx, candidates, heldout, e2_eval_cache)

    ref_summary = {
        "index": int(f_star_idx),
        "config": asdict(f_star["config"]),
        "wga_e1": e1_results[f_star_idx]["wga"],
        "wga_e2": ref_e2["wga"],
        "group_accuracies_e1": e1_results[f_star_idx]["group_accuracies"],
        "group_accuracies_e2": ref_e2["group_accuracies"],
    }

    comparator_results = {
        s_name: _evaluate_selected_candidate(
            sel_idx=selections[s_name][0],
            score_name=selections[s_name][1],
            score_value=selections[s_name][2],
            val_bal_acc=val_bal_acc_by_sel.get(s_name, 0.0),
            mask_count=mask_counts[s_name],
            candidates=candidates,
            heldout=heldout,
            ref_e2=ref_e2,
            e2_eval_cache=e2_eval_cache,
        )
        for s_name in COMPARATOR_NAMES
    }

    return ref_summary, comparator_results, ref_e2


def save_heldout_reports(
    encoder: str,
    config: Dict[str, Any],
    pool_mask_count: int,
    ref_summary: Dict[str, Any],
    comparator_results: Dict[str, Dict[str, Any]],
    delta_sensitivity: Dict[str, Dict[str, Any]],
) -> Path:
    """Persist evaluation summary JSON."""
    out_dir = report_dir_path(
        encoder=encoder,
        val_split=config["val_split"],
        audit_mask_type=config["audit_mask_type"],
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_payload = {
        "config": config,
        "pool_mask_count": int(pool_mask_count),
        "reference_candidate": ref_summary,
        "comparators": comparator_results,
        "delta_sensitivity": delta_sensitivity,
    }

    summary_path = out_dir / "eval_summary.json"
    write_json(summary_payload, summary_path)

    return summary_path


def run_heldout_eval(
    encoder: str,
    val_split: str = C.AUDIT_SPLIT,
    audit_mask_type: str = C.AUDIT_MASK_TYPE,
) -> Dict[str, Any]:
    candidates = load_head_bundle(encoder, pool=C.AUDIT_CANDIDATE_POOL)
    candidate_metrics = load_candidate_audit_metrics(
        encoder=encoder, val_split=val_split, audit_mask_type=audit_mask_type
    )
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
    e2_eval_cache: Dict[int, Dict[str, Any]] = {}

    ref_summary, comparator_results, ref_e2 = evaluate_comparator_outcomes(
        candidates=candidates,
        selections=selections,
        val_bal_acc_by_sel=val_bal_acc_by_sel,
        mask_counts=mask_counts,
        heldout=heldout,
        f_star_idx=f_star_idx,
        f_star=f_star,
        e1_results=e1_results,
        e2_eval_cache=e2_eval_cache,
    )

    delta_sensitivity = evaluate_delta_sensitivity(
        candidates=candidates,
        candidate_metrics=candidate_metrics,
        selections=selections,
        mask_counts=mask_counts,
        heldout=heldout,
        ref_e2=ref_e2,
        e2_eval_cache=e2_eval_cache,
        deltas=C.DELTAS,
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
        comparator_results=comparator_results,
        delta_sensitivity=delta_sensitivity,
    )

    return {
        "config": config,
        "pool_mask_count": int(pool_mask_count),
        "reference_candidate": ref_summary,
        "comparators": comparator_results,
        "delta_sensitivity": delta_sensitivity,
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
