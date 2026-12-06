"""Robustness check: does excluding the three mislabelled species change the results?

In the released Waterbirds labels, three landbird species are labelled waterbird
(Eastern Towhee, Western Meadowlark, Western Wood Pewee). This script rescores every
selector's ALREADY-MADE choice (from eval_summary.json; selection itself is unchanged)
on test_E1/E2 with and without those images, and redoes the design-split diagnostic
(Spearman rho between low S_flip and D-WGA inside F_delta).

    python 15_label_noise_check.py            # all four encoders, V_bal and V_sp, reference masks

Writes reports/label_noise_check_regret.csv and reports/label_noise_check_diagnostic.csv.
First it checks that the "all images" regrets reproduce eval_summary.json; if they don't,
stop: the script is not loading the same heads or features as 11_heldout_eval.py.
"""
import json
import pickle

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import config as C

ENCODERS = ("vit_b16", "clip_vitb16", "convnext_b", "dinov2_b")
SPLITS = ("val_bal", "val_sp")
EXCLUDE = ("Western_Wood_Pewee", "Eastern_Towhee", "Western_Meadowlark")
POOL = "initial"
DELTA = getattr(C, "DELTA", 0.01)


def load_heads(encoder):
    """Read the saved heads directly; works with both manifest layouts
    (settings at the top level, or nested under "config")."""
    manifest = json.loads((C.HEADS_DIR / f"{encoder}.json").read_text())
    heads = []
    for e in manifest:
        cfg = e.get("config", e)
        if cfg.get("pool") != POOL:
            continue
        file = e.get("model") or e.get("model_file") or e.get("path")
        with (C.HEADS_DIR / encoder / file).open("rb") as f:
            heads.append({"model": pickle.load(f), "representation": cfg["representation"]})
    if not heads:
        raise SystemExit(f"no heads with pool '{POOL}' in {C.HEADS_DIR / f'{encoder}.json'}")
    return heads


def split_table(name):
    d = pd.read_csv(C.SPLITS_DIR / f"{name}.csv")
    d["species"] = d.img_filename.str.split("/").str[0].str.split(".", n=1).str[1]
    return d.set_index("img_id")


def summary_path(encoder, split):
    for p in (C.REPORT_DIR / encoder / split / "reference" / "eval_summary.json",
              C.REPORT_DIR / encoder / f"{split}_reference_eval_summary.json"):
        if p.exists():
            return p
    raise SystemExit(f"no eval_summary.json for {encoder}/{split}/reference")


def selections(summary):
    out = {}
    for name, r in summary.get("comparators", {}).items():
        out[name] = int(r["selected_head_index"])
    ds = summary.get("delta_sensitivity", {}).get(str(DELTA)) or summary.get("delta_sensitivity", {}).get("0.01")
    if ds:
        for name in ("audit", "audit_js"):
            out[name] = int(ds["selectors"][name]["selected_head_index"])
    for r in summary.get("selectors", []):          # older layout
        out[r["selector"]] = int(r["selected_index"])
    return out


def wga(pred, y, g):
    return min((pred[g == k] == y[g == k]).mean() for k in np.unique(g))


def main():
    groups = pd.read_csv(C.SPLITS_DIR / "groups_EVAL_ONLY.csv").set_index("img_id").group
    tabs = {n: split_table(n) for n in ("test_E1", "test_E2", "test_D")}
    reg_rows, diag_rows, worst_gap = [], [], 0.0
    for enc in ENCODERS:
        heads = load_heads(enc)
        test = dict(np.load(C.FEATURES_DIR / enc / "original" / "test.npz"))
        ids = test["img_ids"].astype(int)
        preds = {}  # (split, variant) -> heads x images predictions, plus labels/groups
        for name, t in tabs.items():
            k = np.isin(ids, t.index.to_numpy())
            y, gi = test["y"][k].astype(int), ids[k]
            g = groups.loc[gi].to_numpy()
            keep = ~t.loc[gi, "species"].isin(EXCLUDE).to_numpy()
            P = np.stack([h["model"].predict(test[h["representation"]][k]) for h in heads])
            for variant, m in (("all", np.ones_like(keep)), ("excluded", keep)):
                preds[(name, variant)] = np.array([wga(p[m], y[m], g[m]) for p in P])
        for split in SPLITS:
            summary = json.loads(summary_path(enc, split).read_text())
            sel = selections(summary)
            for variant in ("all", "excluded"):
                e1, e2 = preds[("test_E1", variant)], preds[("test_E2", variant)]
                ref = int(max(range(len(heads)), key=lambda i: (e1[i], -i)))
                for name, idx in sel.items():
                    regret = float(e2[ref] - e2[idx])
                    reg_rows.append({"encoder": enc, "val_split": split, "scored_on": variant,
                                     "selector": name, "selected_index": idx, "reference_index": ref, "regret": regret})
                    if variant == "all":
                        reported = (summary.get("comparators", {}).get(name) or
                                    summary.get("delta_sensitivity", {}).get("0.01", {}).get("selectors", {}).get(name) or {}).get("regret")
                        if reported is not None:
                            worst_gap = max(worst_gap, abs(reported - regret))
            # design-split diagnostic, inside F_delta
            cand = pd.read_csv(summary_path(enc, split).parent / "candidates.csv")
            acc = cand["val_bal_acc"].to_numpy()
            F = acc >= acc.max() - DELTA
            s = cand["audit_sflip"].to_numpy()
            for variant in ("all", "excluded"):
                d = preds[("test_D", variant)]
                diag_rows.append({"encoder": enc, "val_split": split, "scored_on": variant, "F_delta": int(F.sum()),
                                  "rho_all_heads": spearmanr(-s, d).correlation,
                                  "rho_inside_F_delta": spearmanr(-s[F], d[F]).correlation if F.sum() > 3 else np.nan})
    print(f"sanity check: largest |regret('all') - eval_summary regret| = {worst_gap:.4f}"
          + ("  OK" if worst_gap < 1e-6 else
             "  <-- small: a few images predicted differently from 11_heldout_eval.py; usable, but say so" if worst_gap < 0.005 else
             "  <-- MISMATCH: not the same heads/features as 11_heldout_eval.py; stop here"))
    R = pd.DataFrame(reg_rows)
    D = pd.DataFrame(diag_rows)
    R.to_csv(C.REPORT_DIR / "label_noise_check_regret.csv", index=False)
    D.to_csv(C.REPORT_DIR / "label_noise_check_diagnostic.csv", index=False)
    order = [s for s in ("audit", "audit_js", "acc", "bal", "wc", "swap", "env", "mask", "wga") if s in set(R.selector)]
    pd.set_option("display.width", 250)
    for split in SPLITS:
        t = R[R.val_split == split].pivot_table(index="selector", columns=["encoder", "scored_on"], values="regret").reindex(order)
        print(f"\nregret, {split} (all images vs. 3 species excluded)\n" + t.round(3).to_string())
    print("\nreference head changed when excluding:",
          (R[R.scored_on == "all"].groupby(["encoder", "val_split"]).reference_index.first()
           != R[R.scored_on == "excluded"].groupby(["encoder", "val_split"]).reference_index.first()).sum(), "of", len(ENCODERS) * len(SPLITS))
    print("\ndesign-split diagnostic\n" + D.pivot_table(index=["encoder", "val_split"], columns="scored_on",
                                                        values="rho_inside_F_delta").round(2).to_string())
    print("\nwrote", C.REPORT_DIR / "label_noise_check_regret.csv", "and", C.REPORT_DIR / "label_noise_check_diagnostic.csv")


if __name__ == "__main__":
    main()
