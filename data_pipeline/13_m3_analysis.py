import argparse
import json
import pickle

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

import config as C

ENCODERS = ("vit_b16", "clip_vitb16", "convnext_b", "dinov2_b")
N_LIST = (50, 100, 200, 400)          
K_LIST = (1, 2, 5, 10)
BUDGET_SEED = 707
BOOT_SEED = getattr(C, "BOOTSTRAP_SEED", 42)
BOOT_ROUNDS = getattr(C, "BOOTSTRAP_ROUNDS", 1000)


def load_npz(encoder, variant, split):
    return dict(np.load(C.FEATURES_DIR / encoder / variant / f"{split}.npz"))


def split_ids(name):
    return pd.read_csv(C.SPLITS_DIR / f"{name}.csv").img_id.to_numpy()


def load_heads(encoder, pool):
    try:
        from dataset import load_head_bundle
    except ImportError:
        load_head_bundle = None
    if load_head_bundle is not None:
        try:
            return load_head_bundle(encoder, pool=pool)
        except ValueError as e:     
            raise SystemExit(f"{e}\nPool names in the saved heads don't include '{pool}'. "
                             "Rerun with --pool set to what 10_audit.py uses (--pool all = every saved head).")
    manifest = json.loads((C.HEADS_DIR / f"{encoder}.json").read_text())
    if pool is not None:
        manifest = [m for m in manifest if m.get("pool") == pool]
    for m in manifest:
        with (C.HEADS_DIR / encoder / m["model"]).open("rb") as f:
            m["model"] = pickle.load(f)
    if not manifest:
        raise SystemExit(f"no heads for {encoder} (pool={pool})")
    return manifest


def group_map():
    g = pd.read_csv(C.SPLITS_DIR / "groups_EVAL_ONLY.csv")
    return dict(zip(g.img_id.astype(int), g.group.astype(int)))


def swap_copy_numbers(npz, mask_type):
    return np.array([int(str(s).rsplit("_", 1)[1]) for s in npz["ids"]])


class Context:
    def __init__(self, encoder, val_split, mask_types, pool):
        self.heads = load_heads(encoder, pool)
        reps = sorted({h["representation"] for h in self.heads})
        val = load_npz(encoder, "original", "val_bal")
        keep = np.isin(val["img_ids"], split_ids(val_split)) if val_split != "val_bal" else np.ones(len(val["img_ids"]), bool)
        self.val_ids = val["img_ids"][keep].astype(int)
        self.y_val = val["y"][keep].astype(int)
        pos = {int(i): k for k, i in enumerate(self.val_ids)}
        self.val_pred = np.stack([h["model"].predict(val[h["representation"]][keep]) for h in self.heads])
        self.bal_acc = np.array([balanced_accuracy_score(self.y_val, p) for p in self.val_pred])

        self.flips, self.swap_img, self.swap_copy = {}, {}, {}
        for m in mask_types:
            sw = load_npz(encoder, f"swap_{m}", "val_bal")
            sk = np.isin(sw["img_ids"], self.val_ids)
            img_pos = np.array([pos[int(i)] for i in sw["img_ids"][sk]])
            sp = np.stack([h["model"].predict(sw[h["representation"]][sk]) for h in self.heads])
            self.flips[m] = sp != self.val_pred[:, img_pos]
            self.swap_img[m] = img_pos
            self.swap_copy[m] = swap_copy_numbers(sw, m)[sk]

        test = load_npz(encoder, "original", "test")
        gm = group_map()
        self.wga = {}
        for name in ("test_E1", "test_E2"):
            k = np.isin(test["img_ids"], split_ids(name))
            y = test["y"][k].astype(int)
            g = np.array([gm[int(i)] for i in test["img_ids"][k]])
            out = []
            for h in self.heads:
                p = h["model"].predict(test[h["representation"]][k])
                out.append(min((p[g == j] == y[g == j]).mean() for j in np.unique(g)))
            self.wga[name] = np.array(out)

    def feasible(self, idx, delta):
        idx = np.asarray(idx)
        best = self.bal_acc[idx].max()
        return idx[self.bal_acc[idx] >= best - delta]

    def audit_pick(self, idx, sflip, delta):
        f = self.feasible(idx, delta)
        return int(min(f, key=lambda i: (sflip[i], i))), len(f)

    def reference(self, idx):
        return int(max(idx, key=lambda i: (self.wga["test_E1"][i], -i)))

    def regret(self, sel, idx):
        return float(self.wga["test_E2"][self.reference(idx)] - self.wga["test_E2"][sel])


def out_dir(encoder, val_split, mask_type=None):
    d = C.REPORT_DIR / encoder / val_split
    if mask_type:
        d = d / mask_type
    d.mkdir(parents=True, exist_ok=True)
    return d


def m2_audit_index(encoder, val_split, mask_type):
    for p in (C.REPORT_DIR / encoder / val_split / mask_type / "selections.json",
              C.REPORT_DIR / encoder / f"{val_split}_{mask_type}_selections.json"):
        if p.exists():
            return int(json.loads(p.read_text())["selections"]["audit"]["selected_index"])
    return None

def run_budget(a):
    ctx = Context(a.encoder, a.val_split, (a.audit_mask_type,), a.pool)
    m, delta = a.audit_mask_type, C.DELTA
    allidx = np.arange(len(ctx.heads))
    n_val = len(ctx.val_ids)
    flips, img, cp = ctx.flips[m], ctx.swap_img[m], ctx.swap_copy[m]

    full_sel, f_size = ctx.audit_pick(allidx, flips.mean(axis=1), delta)
    m2 = m2_audit_index(a.encoder, a.val_split, m)
    print(f"full budget (n={n_val}, K={cp.max() + 1}): picks head {full_sel}, |F_delta|={f_size}"
          + ("" if m2 is None else f"; M2 audit picked {m2} -> {'MATCH' if m2 == full_sel else 'MISMATCH: check pool/delta'}"))

    rng = np.random.default_rng(BUDGET_SEED)
    rows = []
    for n in [x for x in N_LIST if x < n_val] + [n_val]:
        draws = a.draws if n < n_val else 1
        for d in range(draws):
            chosen = np.zeros(n_val, bool)
            chosen[rng.choice(n_val, size=n, replace=False) if n < n_val else np.arange(n_val)] = True
            for K in K_LIST:
                cols = chosen[img] & (cp < K)
                sel, _ = ctx.audit_pick(allidx, flips[:, cols].mean(axis=1), delta)
                rows.append({"encoder": a.encoder, "val_split": a.val_split, "audit_mask_type": m,
                             "n": n, "K": K, "draw": d, "mask_cost": n, "selected_index": sel,
                             "regret": ctx.regret(sel, allidx), "same_as_full": sel == full_sel})
    df = pd.DataFrame(rows)
    summ = (df.groupby(["encoder", "val_split", "audit_mask_type", "n", "K", "mask_cost"])
              .agg(draws=("regret", "size"), regret_mean=("regret", "mean"), regret_sd=("regret", "std"),
                   regret_p05=("regret", lambda r: r.quantile(0.05)),
                   regret_p95=("regret", lambda r: r.quantile(0.95)),
                   share_same_as_full=("same_as_full", "mean"))
              .reset_index())
    od = out_dir(a.encoder, a.val_split, m)
    df.to_csv(od / "budget_draws.csv", index=False)
    summ.to_csv(od / "budget_summary.csv", index=False)
    print(summ.pivot(index="n", columns="K", values="regret_mean").round(3).to_string())
    print("wrote", od / "budget_summary.csv")

def run_crossing(a):
    mts = ("reference", "sam")
    ctx = Context(a.encoder, a.val_split, mts, a.pool)
    delta = C.DELTA
    aug = np.array([h["augmentation"] for h in ctx.heads])
    pools = {"all": np.arange(len(aug)),
             "none+reference": np.where(np.isin(aug, ["none", "reference"]))[0],
             "none+sam": np.where(np.isin(aug, ["none", "sam"]))[0]}
    sflip = {m: ctx.flips[m].mean(axis=1) for m in mts}

    rows = []
    for m in mts:
        for pname, idx in pools.items():
            sel, fs = ctx.audit_pick(idx, sflip[m], delta)
            f = ctx.feasible(idx, delta)
            rows.append({"encoder": a.encoder, "val_split": a.val_split, "audit_mask_type": m,
                         "candidates": pname, "n_candidates": len(idx), "F_delta": fs,
                         "F_delta_share_sam_trained": float(np.mean(aug[f] == "sam")),
                         "F_delta_share_reference_trained": float(np.mean(aug[f] == "reference")),
                         "selected_index": sel, "selected_augmentation": aug[sel],
                         "wga_e2": float(ctx.wga["test_E2"][sel]), "regret": ctx.regret(sel, idx)})
    table = pd.DataFrame(rows)

    key = lambda h: (h.get("pool"), h["balance"], h["regularization"], h["representation"])
    ref_i = {key(h): i for i, h in enumerate(ctx.heads) if h["augmentation"] == "reference"}
    sam_i = {key(h): i for i, h in enumerate(ctx.heads) if h["augmentation"] == "sam"}
    pairs = [(ref_i[k], sam_i[k]) for k in ref_i if k in sam_i]
    r_idx = np.array([p[0] for p in pairs]); s_idx = np.array([p[1] for p in pairs])
    n_val = len(ctx.val_ids)
    rate = {}
    for m in mts:
        cnt = np.zeros((len(ctx.heads), n_val)); tot = np.bincount(ctx.swap_img[m], minlength=n_val)
        for j in range(len(ctx.heads)):
            cnt[j] = np.bincount(ctx.swap_img[m], weights=ctx.flips[m][j].astype(float), minlength=n_val)
        rate[m] = cnt / np.maximum(tot, 1)

    def bias(cols):
        d = {m: rate[m][s_idx][:, cols].mean(1) - rate[m][r_idx][:, cols].mean(1) for m in mts}
        return d["reference"], d["sam"], float(np.mean(d["sam"] - d["reference"]))

    d_ref, d_sam, point = bias(np.arange(n_val))
    rng = np.random.default_rng(BOOT_SEED)
    boots = np.array([bias(rng.integers(0, n_val, n_val))[2] for _ in range(BOOT_ROUNDS)])
    pair_df = pd.DataFrame({"reference_trained_index": r_idx, "sam_trained_index": s_idx,
                            "d_reference_audit": d_ref, "d_sam_audit": d_sam,
                            "agreement_bias": d_sam - d_ref})
    summary = {"encoder": a.encoder, "val_split": a.val_split, "n_pairs": len(pairs),
               "mean_d_reference_audit": float(d_ref.mean()), "mean_d_sam_audit": float(d_sam.mean()),
               "agreement_bias_mean": point,
               "agreement_bias_ci": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
               "pairs_favouring_sam_trained_under_sam_audit": int((d_sam - d_ref < 0).sum()),
               "note": "agreement_bias < 0: the SAM audit makes SAM-trained heads look more invariant, "
                       "relative to their reference-trained twins, than the reference audit does."}
    od = out_dir(a.encoder, a.val_split)
    table.to_csv(od / "crossing.csv", index=False)
    pair_df.to_csv(od / "crossing_pairs.csv", index=False)
    (od / "crossing_summary.json").write_text(json.dumps(summary, indent=2))
    print(table[["audit_mask_type", "candidates", "F_delta", "selected_augmentation", "regret"]].to_string(index=False))
    print(json.dumps({k: summary[k] for k in ("n_pairs", "agreement_bias_mean", "agreement_bias_ci")}))
    print("wrote", od / "crossing.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("analysis", choices=("budget", "crossing"))
    ap.add_argument("--encoder", choices=ENCODERS, required=True)
    ap.add_argument("--val-split", choices=("val_bal", "val_sp"), default="val_bal")
    ap.add_argument("--audit-mask-type", choices=("reference", "sam"), default="reference")
    ap.add_argument("--draws", type=int, default=100, help="random audit sets per n (budget)")
    ap.add_argument("--pool", default=getattr(C, "AUDIT_CANDIDATE_POOL", None),
                    help="candidate pool name; must match what 10_audit.py uses")
    a = ap.parse_args()
    if a.pool in ("", "None", "all"):
        a.pool = None
    (run_budget if a.analysis == "budget" else run_crossing)(a)


if __name__ == "__main__":
    main()

