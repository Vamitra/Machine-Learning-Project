import argparse
import time

import numpy as np
import pandas as pd
from PIL import Image

import config as C
import wbcommon as W


def load_boxes(split):
    cub = C.RAW / "CUB_200_2011"
    for f in ("images.txt", "bounding_boxes.txt"):
        if not (cub / f).exists():
            raise SystemExit(f"Missing {cub / f}. Extract it from CUB_200_2011.tgz (see HANDOFF_SAM.md).")
    ids = pd.read_csv(cub / "images.txt", sep=" ", names=["cub_id", "img_filename"])
    # Box columns are bx/by/bw/bh, not x/y/w/h: the split files already use "y" for the label.
    box = pd.read_csv(cub / "bounding_boxes.txt", sep=" ", names=["cub_id", "bx", "by", "bw", "bh"])
    df = pd.read_csv(C.SPLITS_DIR / f"{split}.csv").merge(ids.merge(box, on="cub_id"),
                                                          on="img_filename", how="left")
    if df.bx.isna().any():
        raise SystemExit(f"{int(df.bx.isna().sum())} images have no CUB box: check the images.txt join")
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train")
    ap.add_argument("--checkpoint", default=str(C.WORK / "sam_vit_h.pth"))
    ap.add_argument("--model-type", default="vit_h")
    a = ap.parse_args()

    df = load_boxes(a.split)
    todo = df[[not W.mask_path("sam", i).exists() for i in df.img_id]]
    print(f"{a.split}: {len(df)} images, {len(df) - len(todo)} already done, {len(todo)} to go")

    # Boxes must lie inside their images; a failure here usually means x/y or w/h are mixed up.
    for r in df.sample(min(50, len(df)), random_state=0).itertuples():
        wdt, hgt = Image.open(C.WATERBIRDS_DIR / r.img_filename).size
        assert 0 <= r.bx < wdt and 0 <= r.by < hgt and r.bx + r.bw <= wdt + 1 and r.by + r.bh <= hgt + 1, \
            f"box outside image for img_id {r.img_id}: {(r.bx, r.by, r.bw, r.bh)} vs {(wdt, hgt)}"

    n_done = 0
    if len(todo):
        import torch
        from segment_anything import SamPredictor, sam_model_registry
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        if dev == "cpu":
            print("WARNING: no GPU. Switch the runtime to a T4; on CPU this takes many hours.")
        pred = SamPredictor(sam_model_registry[a.model_type](checkpoint=a.checkpoint).to(dev))
        t0 = time.time()
        for r in todo.itertuples():
            img = np.asarray(Image.open(C.WATERBIRDS_DIR / r.img_filename).convert("RGB"))
            pred.set_image(img)
            masks, _, _ = pred.predict(box=np.array([r.bx, r.by, r.bx + r.bw, r.by + r.bh]),
                                       multimask_output=False)
            W.save_mask(masks[0], W.mask_path("sam", r.img_id))
            n_done += 1
            if n_done % 200 == 0:
                rate = n_done / (time.time() - t0)
                print(f"  {n_done}/{len(todo)}  ({rate:.1f} img/s, ~{(len(todo) - n_done) / rate / 60:.0f} min left)",
                      flush=True)

    missing = [i for i in df.img_id if not W.mask_path("sam", i).exists()]
    W.write_json({"split": a.split, "n": len(df), "n_present": len(df) - len(missing),
                  "prompt": "CUB bounding box (XYXY = x, y, x+w, y+h)", "model_type": a.model_type,
                  "checkpoint": a.checkpoint, "multimask_output": False,
                  "input": "Waterbirds composite image"},
                 C.REPORT_DIR / f"02b_sam_{a.split}.json")
    print(f"done: {len(df) - len(missing)}/{len(df)} SAM masks present" + (f", {len(missing)} MISSING" if missing else ""))


if __name__ == "__main__":
    main()
