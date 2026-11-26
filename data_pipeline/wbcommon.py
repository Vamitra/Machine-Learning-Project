import hashlib
import json
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

import config as C

GROUP_NAMES = ["landbird_land", "landbird_water", "waterbird_land", "waterbird_water"]

def load_metadata():
    md = pd.read_csv(C.WATERBIRDS_DIR / "metadata.csv")
    need = {"img_id", "img_filename", "y", "split", "place", "place_filename"}
    missing = need - set(md.columns)
    assert not missing, f"metadata.csv missing columns {missing}"
    md["group"] = md["y"] * 2 + md["place"]     # 0..3 in GROUP_NAMES order
    return md.sort_values("img_id").reset_index(drop=True)

def group_counts(df):
    return tuple(int((df["group"] == g).sum()) for g in range(4))

def rng_for(*keys):
    """Deterministic RNG from any mix of ints/strings; independent of processing order."""
    ints = [k if isinstance(k, (int, np.integer)) else zlib.crc32(str(k).encode()) for k in keys]
    return np.random.default_rng(np.random.SeedSequence([int(i) for i in ints]))

def crop_and_resize(source_img, target_img):
    source_width, source_height = source_img.size
    target_width, target_height = target_img.size
    if (source_width < target_width) or (source_height < target_height):
        width_resize = (target_width, int((target_width / source_width) * source_height))
        if (width_resize[0] >= target_width) and (width_resize[1] >= target_height):
            source_resized = source_img.resize(width_resize, Image.LANCZOS)
        else:
            height_resize = (int((target_height / source_height) * source_width), target_height)
            assert (height_resize[0] >= target_width) and (height_resize[1] >= target_height)
            source_resized = source_img.resize(height_resize, Image.LANCZOS)
        return crop_and_resize(source_resized, target_img)
    source_aspect = source_width / source_height
    target_aspect = target_width / target_height
    if source_aspect > target_aspect:
        new_source_width = int(target_aspect * source_height)
        offset = (source_width - new_source_width) // 2
        box = (offset, 0, source_width - offset, source_height)
    else:
        new_source_height = int(source_width / target_aspect)
        offset = (source_height - new_source_height) // 2
        box = (0, offset, source_width, source_height - offset)
    return source_img.crop(box).resize((target_width, target_height), Image.LANCZOS)

def cub_paths(img_filename):
    return (C.CUB_DIR / "images" / img_filename,
            C.SEG_DIR / img_filename.replace(".jpg", ".png"))

def load_soft_seg(img_filename):
    """Soft CUB segmentation in [0,1], HxWx3, exactly as the construction script reads it."""
    return np.asarray(Image.open(cub_paths(img_filename)[1]).convert("RGB")) / 255

def reconstruct_benchmark(img_filename, place_filename):
    """Rebuild one Waterbirds composite from CUB + soft seg + the recorded Places file."""
    img_np = np.asarray(Image.open(cub_paths(img_filename)[0]).convert("RGB"))
    seg_np = load_soft_seg(img_filename)
    place = Image.open(C.PLACES_DIR / "data_large" / place_filename.lstrip("/")).convert("RGB")
    img_black = Image.fromarray(np.around(img_np * seg_np).astype(np.uint8))
    img_resized_np = np.asarray(crop_and_resize(place, img_black))
    img_masked_np = np.around(img_resized_np * (1 - seg_np)).astype(np.uint8)
    return Image.fromarray(np.asarray(img_black) + img_masked_np), seg_np

def binarize(soft_seg, threshold=None):
    t = C.MASK_THRESHOLD if threshold is None else threshold
    return soft_seg.mean(axis=2) >= t

def mask_path(mask_type, img_id):
    return C.MASK_DIR / mask_type / f"{int(img_id):05d}.png"

def load_mask(mask_type, img_id):
    return np.asarray(Image.open(mask_path(mask_type, img_id)).convert("L")) > 127

def save_mask(mask_bool, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask_bool.astype(np.uint8) * 255).save(path)

def swap(x_img, mask_bool, donor_img):
    assert mask_bool.shape == (x_img.size[1], x_img.size[0]), "mask and image sizes differ"
    bg = np.asarray(crop_and_resize(donor_img.convert("RGB"), x_img))
    x = np.asarray(x_img.convert("RGB"))
    return Image.fromarray(np.where(mask_bool[..., None], x, bg))

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def write_json(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str))


def write_csv(df, path, index=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=index)

def side_by_side(images, height=160):
    scaled = [im.resize((max(1, round(im.size[0] * height / im.size[1])), height)) for im in images]
    strip = Image.new("RGB", (sum(s.size[0] for s in scaled) + 4 * (len(scaled) - 1), height), "white")
    x = 0
    for s in scaled:
        strip.paste(s, (x, 0))
        x += s.size[0] + 4
    return strip

def stack_rows(rows):
    w = max(r.size[0] for r in rows)
    out = Image.new("RGB", (w, sum(r.size[1] for r in rows) + 4 * (len(rows) - 1)), "white")
    y = 0
    for r in rows:
        out.paste(r, (0, y))
        y += r.size[1] + 4
    return out
