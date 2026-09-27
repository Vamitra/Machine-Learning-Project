import os
import sys
import numpy as np
import pandas as pd
from PIL import Image, ImageFilter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as C

Image.ANTIALIAS = Image.LANCZOS
sys.path.insert(0, os.environ["GROUP_DRO_SCRIPTS"])
from dataset_utils import combine_and_mask  # noqa: E402 (original code)

rng = np.random.default_rng(0)

def smooth_img(w, h):
    base = rng.integers(0, 256, size=(max(2, h // 8), max(2, w // 8), 3)).astype(np.uint8)
    return Image.fromarray(base).resize((w, h), Image.BILINEAR)

for cat in C.all_extract_categories():
    d = C.PLACES_DIR / "data_large" / cat.lstrip("/")
    d.mkdir(parents=True, exist_ok=True)
    for k in range(40):
        w, h = [(30, 28), (120, 90), (90, 120), (64, 64)][k % 4]
        smooth_img(w, h).save(d / f"{k:08d}.jpg", quality=95)

layout = []
for split, counts in [(0, C.EXPECTED_COUNTS["train"]), (1, C.EXPECTED_COUNTS["val_bal"]),
                      (2, C.EXPECTED_COUNTS["test"])]:
    for g, n in enumerate(counts):
        layout += [(split, g // 2, g % 2)] * n
order = rng.permutation(len(layout))
land = [f"{c}/{k:08d}.jpg" for c in C.WB_PLACE_CATEGORIES[:2] for k in range(40)]
water = [f"{c}/{k:08d}.jpg" for c in C.WB_PLACE_CATEGORIES[2:] for k in range(40)]

rows = []
for img_id, li in enumerate(order, start=1):
    split, y, place = layout[li]
    fname = f"{(img_id % 200) + 1:03d}.Species_{(img_id % 200) + 1}/Bird_{img_id:05d}.jpg"
    w, h = int(rng.integers(40, 72)), int(rng.integers(32, 60))
    bird = smooth_img(w, h)
    yy, xx = np.mgrid[:h, :w]
    ell = (((xx - w / 2) / (w / 3)) ** 2 + ((yy - h / 2) / (h / 3)) ** 2) <= 1
    seg = Image.fromarray((ell * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.5))
    seg = Image.fromarray((np.round(np.asarray(seg) / 51) * 51).astype(np.uint8))  # a few soft levels
    for base, im in [(C.CUB_DIR / "images", bird), (C.SEG_DIR, seg)]:
        p = base / (fname if base != C.SEG_DIR else fname.replace(".jpg", ".png"))
        p.parent.mkdir(parents=True, exist_ok=True)
        im.save(p) if base == C.SEG_DIR else im.save(p, quality=95)
    pf = "/" + (water if place else land)[int(rng.integers(40))].lstrip("/")
    rows.append(dict(img_id=img_id, img_filename=fname, y=y, split=split, place=place, place_filename=pf))
    img_np = np.asarray(Image.open(C.CUB_DIR / "images" / fname).convert("RGB"))
    seg_np = np.asarray(Image.open(C.SEG_DIR / fname.replace(".jpg", ".png")).convert("RGB")) / 255
    place_img = Image.open(C.PLACES_DIR / "data_large" / pf[1:]).convert("RGB")
    img_black = Image.fromarray(np.around(img_np * seg_np).astype(np.uint8))
    combined = combine_and_mask(place_img, seg_np, img_black)
    out = C.WATERBIRDS_DIR / fname
    out.parent.mkdir(parents=True, exist_ok=True)
    combined.save(out)
pd.DataFrame(rows).set_index("img_id").to_csv(C.WATERBIRDS_DIR / "metadata.csv")
print("mock built:", len(rows), "images")
