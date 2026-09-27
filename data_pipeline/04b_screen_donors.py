import shutil
import pandas as pd
from PIL import Image
import config as C
import wbcommon as W


def bird_scores(paths, batch_size=8, workers=2):
    import torch
    from torchvision.models.detection import (FasterRCNN_ResNet50_FPN_V2_Weights,
                                              fasterrcnn_resnet50_fpn_v2)
    from torchvision.transforms.functional import to_tensor

    weights = FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1
    bird = weights.meta["categories"].index("bird")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cpu":
        print("WARNING: no GPU found. Switch the runtime to GPU; on CPU this takes many hours.")
    model = fasterrcnn_resnet50_fpn_v2(weights=weights, box_score_thresh=0.05).eval().to(dev)

    class Donors(torch.utils.data.Dataset):
        def __len__(self):
            return len(paths)

        def __getitem__(self, i):
            return to_tensor(Image.open(paths[i]).convert("RGB"))

    loader = torch.utils.data.DataLoader(Donors(), batch_size=batch_size, num_workers=workers,
                                         collate_fn=list)
    scores = []
    with torch.inference_mode():
        for k, batch in enumerate(loader):
            for out in model([b.to(dev) for b in batch]):
                s = out["scores"][out["labels"] == bird]
                scores.append(float(s.max()) if len(s) else 0.0)
            if k % 100 == 0:
                print(f"  scored {len(scores)}/{len(paths)}", flush=True)
    return scores


def sheet(df, n=24, per_row=8):
    rows = []
    for i in range(0, min(n, len(df)), per_row):
        ims = [Image.open(C.DONOR_DIR / f.lstrip("/")).convert("RGB")
               for f in df.donor_file.iloc[i:i + per_row]]
        rows.append(W.side_by_side(ims, height=110))
    return rows


def main():
    thr = C.BIRD_SCREEN_THRESHOLD
    unscreened = C.MANIFEST_DIR / "donors_unscreened.csv"
    if not unscreened.exists():
        shutil.copy2(C.MANIFEST_DIR / "donors.csv", unscreened)
    donors = pd.read_csv(unscreened)

    cache = C.REPORT_DIR / "04b_bird_scores.csv"
    have = pd.read_csv(cache) if cache.exists() else pd.DataFrame(columns=["donor_file", "bird_score"])
    todo = donors[~donors.donor_file.isin(have.donor_file)]
    if len(todo):
        print(f"running detector on {len(todo)} donors")
        paths = [C.DONOR_DIR / f.lstrip("/") for f in todo.donor_file]
        new = pd.DataFrame({"donor_file": todo.donor_file.values, "bird_score": bird_scores(paths)})
        have = pd.concat([have, new], ignore_index=True)
        C.REPORT_DIR.mkdir(parents=True, exist_ok=True)
        have.to_csv(cache, index=False)
    else:
        print("all donors already scored; reusing", cache)

    df = donors.merge(have, on="donor_file", how="left")
    assert df.bird_score.notna().all()
    df["removed"] = df.bird_score >= thr
    df[~df.removed][["donor_file", "category", "pool"]].to_csv(C.MANIFEST_DIR / "donors.csv", index=False)

    per_cat = (df.groupby(["pool", "category"]).removed.agg(["sum", "count"])
                 .rename(columns={"sum": "removed", "count": "total"}).reset_index())
    for r in per_cat.itertuples():
        print(f"  {r.pool:9s} {r.category:28s} removed {r.removed:4d} of {r.total}")
    summary = {"threshold": thr, "removed": int(df.removed.sum()), "total": len(df),
               "kept_per_pool": df[~df.removed].pool.value_counts().to_dict(),
               "per_category": per_cat.to_dict("records")}
    W.write_json(summary, C.REPORT_DIR / "04b_bird_screen.json")

    removed = df[df.removed].sort_values("bird_score", ascending=False)
    near = df[~df.removed].sort_values("bird_score", ascending=False)
    rows = sheet(removed) + sheet(near)
    if rows:
        W.stack_rows(rows).save(C.REPORT_DIR / "04b_bird_screen_sheet.jpg", quality=85)
    print(f"removed {summary['removed']} of {summary['total']} donors "
          f"(threshold {thr}); kept per pool: {summary['kept_per_pool']}")

if __name__ == "__main__":
    main()
