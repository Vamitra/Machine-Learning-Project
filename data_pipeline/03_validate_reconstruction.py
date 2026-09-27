import io
import numpy as np
import pandas as pd
from PIL import Image
import config as C
import wbcommon as W

def jpeg_roundtrip(img, q):
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=q)
    return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")


def main():
    md = W.load_metadata()
    rng = W.rng_for(C.SEEDS["validation"])
    per_group = int(np.ceil(C.VALIDATION_N / 4))
    sample = pd.concat([md[md.group == g].sample(per_group, random_state=int(rng.integers(2**31)))
                        for g in range(4)])

    recs, grid_rows = [], []
    for k, r in enumerate(sample.itertuples()):
        released = np.asarray(Image.open(C.WATERBIRDS_DIR / r.img_filename).convert("RGB"), dtype=float)
        recon, soft = W.reconstruct_benchmark(r.img_filename, r.place_filename)
        recon_q = jpeg_roundtrip(recon, C.BENCHMARK_JPEG_QUALITY)
        diff = np.abs(np.asarray(recon_q, dtype=float) - released).mean(axis=2)
        diff_raw = np.abs(np.asarray(recon, dtype=float) - released).mean(axis=2)
        bird = soft.mean(axis=2) >= 0.5
        recs.append({
            "img_id": r.img_id, "group": W.GROUP_NAMES[r.group],
            "mae": diff.mean(), "mae_bird": diff[bird].mean() if bird.any() else np.nan,
            "mae_background": diff[~bird].mean() if (~bird).any() else np.nan,
            "mae_no_reencode": diff_raw.mean(),
        })
        if k % per_group < 3:  
            amp = Image.fromarray(np.clip(diff * 10, 0, 255).astype(np.uint8)).convert("RGB")
            grid_rows.append(W.side_by_side([Image.fromarray(released.astype(np.uint8)), recon_q, amp]))

    df = pd.DataFrame(recs)
    df["pass"] = df.mae <= C.VALIDATION_MAE_MAX
    C.REPORT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(C.REPORT_DIR / "03_validation.csv", index=False)
    W.stack_rows(grid_rows).save(C.REPORT_DIR / "03_validation_grid.jpg", quality=90)
    summary = {
        "n": len(df), "all_pass": bool(df["pass"].all()), "n_fail": int((~df["pass"]).sum()),
        "mae_median": df.mae.median(), "mae_max": df.mae.max(),
        "mae_bird_median": df.mae_bird.median(), "mae_background_median": df.mae_background.median(),
        "mae_no_reencode_median": df.mae_no_reencode.median(), "threshold": C.VALIDATION_MAE_MAX,
    }
    W.write_json(summary, C.REPORT_DIR / "03_validation.json")
    for k, v in summary.items():
        print(f"  {k}: {v}")
    print("grid (released | ours | |diff| x10):", C.REPORT_DIR / "03_validation_grid.jpg")
    if not summary["all_pass"]:
        print(df[~df["pass"]].to_string(index=False))
        raise SystemExit("Some reconstructions exceed the tolerance: check the failing groups/regions...")


if __name__ == "__main__":
    main()
