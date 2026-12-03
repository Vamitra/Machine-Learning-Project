"""Step 14: the central Milestone 3 figure -- audit regret against mask IoU (RQ2).

    python 14_mask_error_figure.py --val-split val_bal
    python 14_mask_error_figure.py --val-split val_sp

One panel per encoder. x = realized median IoU of each mask condition with the reference
mask on that validation split; y = regret of the primary audit selector (S_flip in F_delta)
on test_E2, with its paired bootstrap 95% interval. Dilation (retained background) and erosion
(deleted object) are separate curves that both start at the reference mask (IoU = 1); SAM and
box masks are separate points. The dotted line is worst-class validation, which uses no masks,
so it does not change across conditions.

Reads the eval_summary.json written by 11_heldout_eval.py for every condition, and the
realized IoU from reports/02c_edited_masks_val_bal.csv and reports/07_quality_sam_val_bal.csv.
Writes reports/m3/regret_vs_iou_<split>.png and a .csv with every plotted number.
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config as C

ENCODERS = [("vit_b16", "Supervised ViT-B/16"), ("clip_vitb16", "CLIP ViT-B/16"),
            ("convnext_b", "ConvNeXt-B"), ("dinov2_b", "DINOv2-B")]
LEVELS = ("090", "080", "070", "060")
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#1f1f1f", "#6b6b6b", "#e6e6e6"


def eval_summary(encoder, split, cond):
    for p in (C.REPORT_DIR / encoder / split / cond / "eval_summary.json",
              C.REPORT_DIR / encoder / f"{split}_{cond}_eval_summary.json"):
        if p.exists():
            return json.loads(p.read_text())
    return None


def selector_row(summary, name):
    for s in summary["selectors"]:
        if s["selector"] == name:
            return s
    raise KeyError(name)


def realized_iou(split):
    """Median realized IoU per condition on the images of this validation split."""
    keep = set(pd.read_csv(C.SPLITS_DIR / f"{split}.csv").img_id)
    out = {"reference": 1.0}
    ed = pd.read_csv(C.REPORT_DIR / "02c_edited_masks_val_bal.csv")
    ed = ed[ed.img_id.isin(keep)]
    out.update(ed.groupby("condition").iou.median().to_dict())
    sam = C.REPORT_DIR / "07_quality_sam_val_bal.csv"
    if sam.exists():
        s = pd.read_csv(sam)
        out["sam"] = float(s[s.img_id.isin(keep)].iou.median())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val-split", choices=("val_bal", "val_sp"), default="val_bal")
    a = ap.parse_args()
    iou = realized_iou(a.val_split)
    conds = ["reference", "sam", "box"] + [f"{k}_{l}" for k in ("dilate", "erode") for l in LEVELS]

    rows = []
    for enc, _ in ENCODERS:
        for cond in conds:
            s = eval_summary(enc, a.val_split, cond)
            if s is None:
                continue
            r = selector_row(s, "audit")
            rows.append({"encoder": enc, "val_split": a.val_split, "condition": cond,
                         "realized_median_iou": iou.get(cond, np.nan), "selected_index": r["selected_index"],
                         "regret": r["regret"], "ci_lower": r["ci_lower"], "ci_upper": r["ci_upper"],
                         "worst_class_regret": selector_row(s, "wc")["regret"]})
    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit("no eval_summary.json found: run 10/11 for the mask conditions first")
    missing = [(e, c) for e, _ in ENCODERS for c in conds
               if not ((df.encoder == e) & (df.condition == c)).any()]
    if missing:
        print(f"note: {len(missing)} encoder/condition results missing, e.g. {missing[:4]}")

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlesize": 10})
    fig, axes = plt.subplots(2, 2, figsize=(8.6, 6.4), sharex=True, sharey=True)
    for ax, (enc, title) in zip(axes.flat, ENCODERS):
        d = df[df.encoder == enc].set_index("condition")
        ax.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.axhline(0, color=MUTED, linewidth=0.8)
        if "reference" in d.index:
            ax.axhline(d.loc["reference", "worst_class_regret"], color=MUTED, linestyle=":", linewidth=1.5,
                       label="Worst-class validation (no masks)")
        for kind, color, marker, ls, label, dx in (("dilate", BLUE, "o", "-", "Dilation (retained background)", 0.004),
                                                   ("erode", ORANGE, "s", "--", "Erosion (deleted object)", -0.004)):
            seq = [c for c in ["reference"] + [f"{kind}_{l}" for l in LEVELS] if c in d.index]
            if len(seq) < 2:
                continue
            p = d.loc[seq]
            ax.errorbar(p.realized_median_iou + dx, p.regret,   # small dodge so error bars at equal IoU don't overlap
                        yerr=[p.regret - p.ci_lower, p.ci_upper - p.regret],
                        color=color, marker=marker, markersize=6.5, linewidth=2, linestyle=ls,
                        elinewidth=1, capsize=2.5, markeredgecolor="white", markeredgewidth=1, label=label)
        for cond, marker, label in (("sam", "D", "SAM"), ("box", "^", "Box")):
            if cond in d.index:
                r = d.loc[cond]
                ax.errorbar([r.realized_median_iou], [r.regret], yerr=[[r.regret - r.ci_lower], [r.ci_upper - r.regret]],
                            color=INK, marker=marker, markersize=7, linestyle="none", elinewidth=1, capsize=2.5,
                            markerfacecolor="white", markeredgewidth=1.5, label=f"{label} masks")
                ax.annotate(label, (r.realized_median_iou, r.regret), xytext=(6, -3),
                            textcoords="offset points", fontsize=8, color=INK)
        ax.set_title(title, loc="left", color=INK)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes[1]:
        ax.set_xlabel("Mask IoU with reference (realized median)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Audit selection regret (WGA)")
    axes[0, 0].set_xlim(1.02, min(0.5, df.realized_median_iou.min() - 0.03))   # worse masks to the right
    handles, labels = axes[0, 0].get_legend_handles_labels()
    for ax in axes.flat[1:]:
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in labels:
                handles.append(h); labels.append(l)
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=8.5)
    split_name = {"val_bal": "balanced validation (V_bal)", "val_sp": "spurious validation (V_sp)"}[a.val_split]
    fig.suptitle(f"Audit regret against mask error, {split_name}", x=0.02, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0.08, 1, 0.96))

    out = C.REPORT_DIR / "m3"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"regret_vs_iou_{a.val_split}.png", dpi=200)
    df.to_csv(out / f"regret_vs_iou_{a.val_split}.csv", index=False)
    print("wrote", out / f"regret_vs_iou_{a.val_split}.png", "and", out / f"regret_vs_iou_{a.val_split}.csv")


if __name__ == "__main__":
    main()
