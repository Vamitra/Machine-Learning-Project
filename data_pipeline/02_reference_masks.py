from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from PIL import Image
import config as C
import wbcommon as W

ALT_THRESHOLDS = (0.25, 0.75)

def iou(a, b):
    u = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / u) if u else 1.0

def one(row):
    img_id, fname = int(row[0]), row[1]
    soft = W.load_soft_seg(fname)
    wb_size = Image.open(C.WATERBIRDS_DIR / fname).size          
    size_ok = (soft.shape[1], soft.shape[0]) == wb_size
    m = W.binarize(soft)
    W.save_mask(m, W.mask_path("reference", img_id))
    s = soft.mean(axis=2)
    vals = np.unique(np.round(s * 255).astype(np.uint8))
    return {
        "img_id": img_id, "height": s.shape[0], "width": s.shape[1], "size_matches_waterbirds": size_ok,
        "area_frac": float(m.mean()), "soft_boundary_frac": float(((s > 0) & (s < 1)).mean()),
        "iou_vs_t025": iou(m, W.binarize(soft, ALT_THRESHOLDS[0])),
        "iou_vs_t075": iou(m, W.binarize(soft, ALT_THRESHOLDS[1])),
        "n_unique_values": len(vals), "unique_values_head": " ".join(map(str, vals[:8])),
    }

def main(workers=8):
    md = W.load_metadata()
    rows = list(zip(md.img_id, md.img_filename))
    with ProcessPoolExecutor(workers) as ex:
        recs = list(ex.map(one, rows, chunksize=64))
    df = pd.DataFrame(recs).merge(md[["img_id", "split"]], on="img_id")
    df["mask_path"] = [str(W.mask_path("reference", i).relative_to(C.OUT)) for i in df.img_id]
    C.MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    df.drop(columns=["unique_values_head", "n_unique_values"]).to_csv(
        C.MANIFEST_DIR / "reference_masks.csv", index=False)

    summary = {
        "n": len(df), "threshold": C.MASK_THRESHOLD,
        "size_mismatches": int((~df.size_matches_waterbirds).sum()),
        "empty_masks": int((df.area_frac == 0).sum()),
        "area_frac_median": float(df.area_frac.median()),
        "soft_boundary_frac_median": float(df.soft_boundary_frac.median()),
        "iou_vs_t025_median": float(df.iou_vs_t025.median()), "iou_vs_t025_p05": float(df.iou_vs_t025.quantile(.05)),
        "iou_vs_t075_median": float(df.iou_vs_t075.median()), "iou_vs_t075_p05": float(df.iou_vs_t075.quantile(.05)),
        "example_soft_values": df.unique_values_head.iloc[:5].tolist(),
    }
    W.write_json(summary, C.REPORT_DIR / "02_reference_masks.json")
    for k, v in summary.items():
        print(f"  {k}: {v}")
    if summary["size_mismatches"] or summary["empty_masks"]:
        raise SystemExit("Size mismatches or empty masks: inspect before continuing.")

if __name__ == "__main__":
    main()
