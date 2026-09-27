import argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import binary_erosion
import config as C
import wbcommon as W


def one(args):
    img_id, mask_type = args
    M, Mh = W.load_mask("reference", img_id), W.load_mask(mask_type, img_id)
    assert M.shape == Mh.shape, f"size mismatch for {img_id}"
    a = M.sum()
    e_ret, e_del = (Mh & ~M).sum() / a, (M & ~Mh).sum() / a
    iou = (M & Mh).sum() / (M | Mh).sum()
    assert abs(iou - (1 - e_del) / (1 + e_ret)) < 1e-9     # Eq. 1 holds exactly
    return {"img_id": img_id, "iou": iou, "e_ret": e_ret, "e_del": e_del, "area_ratio": Mh.sum() / a,
            "is_empty": not Mh.any()}

def outline(m):
    return m & ~binary_erosion(m, iterations=2)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mask-type", required=True)
    ap.add_argument("--split", default="train")
    a = ap.parse_args()
    split = pd.read_csv(C.SPLITS_DIR / f"{a.split}.csv")
    missing = [i for i in split.img_id if not W.mask_path(a.mask_type, i).exists()]
    if missing:
        raise SystemExit(f"{len(missing)} {a.mask_type} masks missing for {a.split} (e.g. {missing[:3]})")

    with ProcessPoolExecutor(8) as ex:
        df = pd.DataFrame(ex.map(one, [(i, a.mask_type) for i in split.img_id], chunksize=64))
    C.REPORT_DIR.mkdir(parents=True, exist_ok=True)
    name = f"07_quality_{a.mask_type}_{a.split}"
    df.to_csv(C.REPORT_DIR / f"{name}.csv", index=False)
    q = lambda c: {k: float(df[c].quantile(v)) for k, v in (("p05", .05), ("median", .5), ("p95", .95))}
    summary = {"mask_type": a.mask_type, "split": a.split, "n": len(df), "empty_masks": int(df.is_empty.sum()),
               "iou": q("iou"), "e_ret": q("e_ret"), "e_del": q("e_del"),
               "frac_iou_below_0.5": float((df.iou < 0.5).mean())}
    W.write_json(summary, C.REPORT_DIR / f"{name}.json")
    for k, v in summary.items():
        print(f"  {k}: {v}")
    worst = df.nsmallest(12, "iou").merge(split, on="img_id")
    tiles = []
    for r in worst.itertuples():
        x = np.asarray(Image.open(C.WATERBIRDS_DIR / r.img_filename).convert("RGB")).copy()
        x[outline(W.load_mask("reference", r.img_id))] = [0, 255, 0]
        x[outline(W.load_mask(a.mask_type, r.img_id))] = [255, 0, 0]
        tiles.append(Image.fromarray(x))
    W.stack_rows([W.side_by_side(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]).save(
        C.REPORT_DIR / f"{name}_worst.jpg", quality=90)
    print("worst-12 grid (green = reference, red = estimate):", C.REPORT_DIR / f"{name}_worst.jpg")

if __name__ == "__main__":
    main()
