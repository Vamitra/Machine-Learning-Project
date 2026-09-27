"""Check that your local data (or your features) match what the pipeline produced.

    python verify_data.py                      # after `06_publish.sh pull`
    python verify_data.py --features vit_b16   # after extracting features

Prints [PASS] / [FAIL] per check and ends with ALL CHECKS PASSED or a list of failures.
Also writes reports/verify_mask_overlay.jpg (reference masks tinted red) to look at.
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from PIL import Image

import config as C
import wbcommon as W

RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok)))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


def _mask_row(args):
    img_id, fname = args
    mp = W.mask_path("reference", img_id)
    if not mp.exists():
        return img_id, None, None, None
    m = np.asarray(Image.open(mp).convert("L")) > 127
    wb = Image.open(C.WATERBIRDS_DIR / fname).size
    return img_id, (m.shape[1], m.shape[0]) == wb, float(m.mean()), m.shape


def verify_data():
    info_path = C.SPLITS_DIR / "SPLITS_INFO.json"
    check("metadata present", info_path.exists(), str(C.SPLITS_DIR))
    if not info_path.exists():
        return
    info = json.loads(info_path.read_text())
    bad = [n for n, h in info["sha256_16"].items()
           if W.sha256_file(C.SPLITS_DIR / f"{n}.csv") != h]
    check("split files match their recorded hashes", not bad, f"mismatched: {bad}" if bad else
          f"train hash {info['sha256_16']['train']}")

    groups = pd.read_csv(C.SPLITS_DIR / "groups_EVAL_ONLY.csv")[["img_id", "group"]]
    wrong = []
    for name, exp in C.EXPECTED_COUNTS.items():
        df = pd.read_csv(C.SPLITS_DIR / f"{name}.csv").merge(groups, on="img_id")
        if W.group_counts(df) != exp:
            wrong.append(name)
    check("group counts match Table 2", not wrong, f"wrong: {wrong}" if wrong else "all 6 splits")

    allimg = pd.concat([pd.read_csv(C.SPLITS_DIR / f"{s}.csv") for s in ("train", "val_bal", "test")])
    missing = [f for f in allimg.img_filename if not (C.WATERBIRDS_DIR / f).exists()]
    check("all 11788 Waterbirds images present", len(allimg) == 11788 and not missing,
          f"{len(missing)} missing" if missing else str(C.WATERBIRDS_DIR))

    ref = pd.read_csv(C.MANIFEST_DIR / "reference_masks.csv").set_index("img_id")
    with ProcessPoolExecutor(8) as ex:
        rows = list(ex.map(_mask_row, zip(allimg.img_id, allimg.img_filename), chunksize=64))
    n_missing = sum(r[1] is None for r in rows)
    n_size = sum(r[1] is False for r in rows)
    n_area = sum(r[2] is not None and abs(r[2] - ref.loc[r[0], "area_frac"]) > 1e-9 for r in rows)
    check("reference masks: all 11788 present", n_missing == 0, f"{n_missing} missing" if n_missing else "")
    check("reference masks: same size as their images", n_size == 0, f"{n_size} mismatched" if n_size else "")
    check("reference masks: identical to Member 1's (area per mask)", n_area == 0,
          f"{n_area} differ" if n_area else f"median area {ref.area_frac.median():.3f} of the image")

    donors = pd.read_csv(C.MANIFEST_DIR / "donors.csv")
    scores_p = C.REPORT_DIR / "04b_bird_scores.csv"
    removed = set()
    if scores_p.exists():
        sc = pd.read_csv(scores_p)
        removed = set(sc[sc.bird_score >= C.BIRD_SCREEN_THRESHOLD].donor_file)
    for mp in sorted(C.MANIFEST_DIR.glob("swaps_*_*.csv")):
        sw = pd.read_csv(mp)
        miss = [p for p in sw.path if not (C.OUT / p).exists()]
        check(f"{mp.stem}: all {len(sw)} images present", not miss, f"{len(miss)} missing" if miss else "")
        check(f"{mp.stem}: only screened donors used",
              set(sw.donor_file) <= set(donors.donor_file) and not (set(sw.donor_file) & removed))

    rng = W.rng_for(0)
    pick = pd.read_csv(C.SPLITS_DIR / "train.csv").sample(8, random_state=int(rng.integers(2**31)))
    tiles = []
    for r in pick.itertuples():
        x = np.asarray(Image.open(C.WATERBIRDS_DIR / r.img_filename).convert("RGB")).copy()
        m = W.load_mask("reference", r.img_id)
        x[m] = (0.5 * x[m] + [127, 0, 0]).astype(np.uint8)
        tiles.append(Image.fromarray(x))
    out = C.REPORT_DIR / "verify_mask_overlay.jpg"
    W.stack_rows([W.side_by_side(tiles[:4]), W.side_by_side(tiles[4:])]).save(out, quality=90)
    print(f"       look at {out}: red should cover each bird and little else")


def verify_features(encoder):
    from dataset import EXTRACT, WaterbirdsImages, feature_path
    for variant, splits in EXTRACT.items():
        mask_type = None if variant == "original" else variant.replace("swap_", "")
        for split in splits:
            if mask_type and not (C.MANIFEST_DIR / f"swaps_{mask_type}_{split}.csv").exists():
                print(f"[SKIP] {variant}/{split}: those swaps don't exist yet")
                continue
            p = feature_path(encoder, variant, split)
            if not p.exists():
                check(f"{variant}/{split}", False, f"missing {p}")
                continue
            z = np.load(p)
            ds = WaterbirdsImages(split, mask_type=mask_type)
            ok_ids = len(z["ids"]) == len(ds) and (z["ids"] == np.array(ds.ids)).all()
            ok_y = ok_ids and (z["y"] == ds.y).all()
            f = z["final"]
            ok_f = f.ndim == 2 and np.isfinite(f).all() and f.std(axis=0).max() > 0
            inter = z["intermediate"] if "intermediate" in z else None
            ok_i = inter is not None and inter.shape[0] == len(ds) and np.isfinite(inter).all()
            check(f"{variant}/{split}: rows and order match the dataset", ok_ids and ok_y, f"{len(ds)} rows")
            check(f"{variant}/{split}: final features finite and non-constant", ok_f, f"dim {f.shape[1]}")
            check(f"{variant}/{split}: intermediate features present", ok_i,
                  f"dim {inter.shape[1]}" if inter is not None else "missing (needed for widening step W3)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", metavar="ENCODER", help="check features for this encoder instead of the data")
    a = ap.parse_args()
    C.REPORT_DIR.mkdir(parents=True, exist_ok=True)
    verify_features(a.features) if a.features else verify_data()
    failed = [n for n, ok in RESULTS if not ok]
    print("\nALL CHECKS PASSED" if not failed else f"\n{len(failed)} CHECK(S) FAILED: {failed}")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
