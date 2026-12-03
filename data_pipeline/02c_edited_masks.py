import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import distance_transform_edt

import config as C
import wbcommon as W

TARGETS = (0.9, 0.8, 0.7, 0.6)
TOL = 0.01         
COND = [f"dilate_{int(round(t * 100)):03d}" for t in TARGETS] + \
       [f"erode_{int(round(t * 100)):03d}" for t in TARGETS]


def pick_radius(sorted_d, n_target, keep_above):
    u = np.unique(sorted_d)
    upto = np.searchsorted(sorted_d, u, side="right")           
    counts = (len(sorted_d) - upto) if keep_above else upto
    r_opts = np.r_[0.0, u]
    c_opts = np.r_[len(sorted_d) if keep_above else 0, counts]
    k = int(np.argmin(np.abs(c_opts - n_target)))
    return float(r_opts[k])


def edit_one(M, target, kind):
    a = int(M.sum())
    if kind == "dilate":
        d = distance_transform_edt(~M)                              
        need = a * (1.0 / target - 1.0)                             
        r = pick_radius(np.sort(d[~M]), need, keep_above=False)
        out = M | ((d <= r) & ~M) if r > 0 else M.copy()
    else:
        d = distance_transform_edt(M)                               
        need = a * target                                           
        r = pick_radius(np.sort(d[M]), need, keep_above=True)
        out = M & (d > r) if r > 0 else M.copy()
    return out, r


def box_mask(shape, bx, by, bw, bh):
    h, w = shape
    m = np.zeros(shape, bool)
    x0, y0 = max(0, int(np.floor(bx))), max(0, int(np.floor(by)))
    x1, y1 = min(w, int(np.ceil(bx + bw))), min(h, int(np.ceil(by + bh)))
    m[y0:y1, x0:x1] = True
    return m


def stats(M, Mh):
    a = M.sum()
    e_ret, e_del = (Mh & ~M).sum() / a, (M & ~Mh).sum() / a
    iou = (M & Mh).sum() / (M | Mh).sum()
    assert abs(iou - (1 - e_del) / (1 + e_ret)) < 1e-9        
    return float(iou), float(e_ret), float(e_del)


def process(row):
    img_id = int(row["img_id"])
    M = W.load_mask("reference", img_id)
    if not M.any():
        raise ValueError(f"empty reference mask for img_id {img_id}")
    out = []
    for t in TARGETS:
        for kind in ("dilate", "erode"):
            name = f"{kind}_{int(round(t * 100)):03d}"
            p = W.mask_path(name, img_id)
            if p.exists():
                Mh, r = W.load_mask(name, img_id), np.nan             
            else:
                Mh, r = edit_one(M, t, kind)
                W.save_mask(Mh, p)
            iou, e_ret, e_del = stats(M, Mh)
            out.append({"img_id": img_id, "condition": name, "kind": kind, "target_iou": t, "radius": r,
                        "iou": iou, "e_ret": e_ret, "e_del": e_del, "reached": abs(iou - t) <= TOL})
    p = W.mask_path("box", img_id)
    if p.exists():
        Mh = W.load_mask("box", img_id)
    else:
        Mh = box_mask(M.shape, row["bx"], row["by"], row["bw"], row["bh"])
        W.save_mask(Mh, p)
    iou, e_ret, e_del = stats(M, Mh)
    out.append({"img_id": img_id, "condition": "box", "kind": "box", "target_iou": np.nan, "radius": np.nan,
                "iou": iou, "e_ret": e_ret, "e_del": e_del, "reached": True})
    return out


def load_boxes(split):
    cub = C.RAW / "CUB_200_2011"
    for f in ("images.txt", "bounding_boxes.txt"):
        if not (cub / f).exists():
            raise SystemExit(f"Missing {cub / f}: copy it from Drive data/cub_meta/ (see the SAM handoff).")
    ids = pd.read_csv(cub / "images.txt", sep=" ", names=["cub_id", "img_filename"])
    box = pd.read_csv(cub / "bounding_boxes.txt", sep=" ", names=["cub_id", "bx", "by", "bw", "bh"])
    df = pd.read_csv(C.SPLITS_DIR / f"{split}.csv").merge(ids.merge(box, on="cub_id"),
                                                          on="img_filename", how="left")
    if df.bx.isna().any():
        raise SystemExit(f"{int(df.bx.isna().sum())} images have no CUB box: check the images.txt join")
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val_bal")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()

    df = load_boxes(a.split)
    missing = [i for i in df.img_id if not W.mask_path("reference", i).exists()]
    if missing:
        raise SystemExit(f"{len(missing)} reference masks missing (e.g. {missing[:3]}): run pull first")

    with ProcessPoolExecutor(a.workers) as ex:
        rows = [r for chunk in ex.map(process, df.to_dict("records"), chunksize=16) for r in chunk]
    res = pd.DataFrame(rows)

    C.REPORT_DIR.mkdir(parents=True, exist_ok=True)
    name = f"02c_edited_masks_{a.split}"
    res.to_csv(C.REPORT_DIR / f"{name}.csv", index=False)
    summ = (res.groupby("condition")
              .agg(n=("iou", "size"), iou_median=("iou", "median"),
                   iou_p05=("iou", lambda s: s.quantile(.05)), iou_p95=("iou", lambda s: s.quantile(.95)),
                   e_ret_median=("e_ret", "median"), e_del_median=("e_del", "median"),
                   frac_reached=("reached", "mean"), radius_median=("radius", "median"))
              .reindex(COND + ["box"]))
    W.write_json({"split": a.split, "targets": TARGETS, "tolerance": TOL,
                  "summary": summ.reset_index().to_dict("records")}, C.REPORT_DIR / f"{name}.json")
    print(summ.round(3).to_string())

    from scipy.ndimage import binary_erosion
    outline = lambda m: m & ~binary_erosion(m, iterations=2)
    tiles = []
    for r in df.sample(4, random_state=0).itertuples():
        x = np.asarray(Image.open(C.WATERBIRDS_DIR / r.img_filename).convert("RGB"))
        M = W.load_mask("reference", r.img_id)
        row = []
        for cond in ("reference", "dilate_070", "erode_070", "box", "dilate_060", "erode_060"):
            t = x.copy()
            t[outline(M)] = [0, 255, 0]
            t[outline(W.load_mask(cond, r.img_id))] = [255, 0, 0]
            row.append(Image.fromarray(t))
        tiles.append(W.side_by_side(row))
    W.stack_rows(tiles).save(C.REPORT_DIR / f"{name}_qc.jpg", quality=90)
    print("wrote", C.REPORT_DIR / f"{name}.csv", "and QC grid", C.REPORT_DIR / f"{name}_qc.jpg",
          "(columns: reference, dilate_070, erode_070, box, dilate_060, erode_060; green = reference, red = condition)")
    bad = summ[summ.frac_reached < 0.95]
    if len(bad):
        print("NOTE: these conditions missed their target IoU on >5% of images:", list(bad.index))


if __name__ == "__main__":
    main()
