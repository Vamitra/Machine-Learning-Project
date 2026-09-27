import argparse
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
from PIL import Image
import config as C
import wbcommon as W

def out_path(mask_type, split, img_id, copy):
    return C.SWAP_DIR / mask_type / split / f"{int(img_id):05d}_{copy}.jpg"


def plan(split, mask_type, pool, copies):
    items = pd.read_csv(C.SPLITS_DIR / f"{split}.csv")
    donors = pd.read_csv(C.MANIFEST_DIR / "donors.csv")
    donors = donors[donors.pool == pool].donor_file.tolist()
    assert donors, f"no donors in pool {pool}"
    rows = []
    for r in items.itertuples():
        for c in range(copies):
            d = donors[int(W.rng_for(C.SEEDS["swaps"], pool, int(r.img_id), c).integers(len(donors)))]
            rows.append({"swap_id": f"{mask_type}_{int(r.img_id):05d}_{c}", "img_id": int(r.img_id),
                         "copy": c, "y": int(r.y), "img_filename": r.img_filename, "donor_file": d,
                         "path": str(out_path(mask_type, split, r.img_id, c).relative_to(C.OUT))})
    return pd.DataFrame(rows)

def make(args):
    row, mask_type = args
    dst = C.OUT / row["path"]
    if dst.exists():
        return "skip"
    x = Image.open(C.WATERBIRDS_DIR / row["img_filename"]).convert("RGB")
    m = W.load_mask(mask_type, row["img_id"])
    donor = Image.open(C.DONOR_DIR / row["donor_file"].lstrip("/"))
    dst.parent.mkdir(parents=True, exist_ok=True)
    W.swap(x, m, donor).save(dst, quality=C.SWAP_JPEG_QUALITY)
    return "made"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train")
    ap.add_argument("--mask-type", default="reference")
    ap.add_argument("--pool", default="train_aug")
    ap.add_argument("--copies", type=int, default=C.COPIES_PER_TRAIN_IMAGE)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    df = plan(a.split, a.mask_type, a.pool, a.copies)
    missing = [i for i in df.img_id.unique() if not W.mask_path(a.mask_type, i).exists()]
    if missing:
        raise SystemExit(f"{len(missing)} masks missing under masks/{a.mask_type}/ (e.g. {missing[:3]})")
    old_manifest = C.MANIFEST_DIR / f"swaps_{a.mask_type}_{a.split}.csv"
    if old_manifest.exists():
        old = pd.read_csv(old_manifest)[["path", "donor_file"]].rename(columns={"donor_file": "old"})
        cmp = df.merge(old, on="path", how="left")
        stale = cmp[cmp.old.notna() & (cmp.old != cmp.donor_file)]
        for p in stale.path:
            (C.OUT / p).unlink(missing_ok=True)
        if len(stale):
            print(f"  donors changed for {len(stale)} swaps; regenerating those")
    with ProcessPoolExecutor(a.workers) as ex:
        status = list(ex.map(make, [(r, a.mask_type) for r in df.to_dict("records")], chunksize=32))
    print(f"  made {status.count('made')}, skipped {status.count('skip')} existing")
    C.MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    name = f"swaps_{a.mask_type}_{a.split}"
    df.drop(columns=["img_filename"]).to_csv(C.MANIFEST_DIR / f"{name}.csv", index=False)
    W.write_json({"args": vars(a), "n": len(df), "decisions": C.decisions_snapshot()},
                 C.REPORT_DIR / f"05_{name}.json")
    qc = df.sample(min(12, len(df)), random_state=0)
    rows = [W.side_by_side([Image.open(C.WATERBIRDS_DIR / r.img_filename).convert("RGB"),
                            Image.open(C.OUT / r.path)]) for r in qc.itertuples()]
    C.REPORT_DIR.mkdir(parents=True, exist_ok=True)
    W.stack_rows(rows).save(C.REPORT_DIR / f"05_{name}_qc.jpg", quality=90)
    print("wrote", C.MANIFEST_DIR / f"{name}.csv")

if __name__ == "__main__":
    main()
