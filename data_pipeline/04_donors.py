import shutil
import pandas as pd
from PIL import Image
import config as C
import wbcommon as W


def main():
    pools = C.DONOR_POOLS
    cats = [c for p in pools.values() for c in p]
    assert len(cats) == len(set(cats)), "donor pools must be disjoint by category"
    assert not set(cats) & set(C.WB_PLACE_CATEGORIES), "donor pools must not reuse Waterbirds categories"
    used = set(W.load_metadata().place_filename)
    rows = []
    for pool, categories in pools.items():
        for cat in categories:
            src = C.PLACES_DIR / "data_large" / cat.lstrip("/")
            files = sorted(p.name for p in src.glob("*.jpg"))
            if not files:
                raise SystemExit(f"No images for {cat} under {src}. Was it extracted in step 00?")
            files = [f for f in files if f"{cat}/{f}" not in used]
            rng = W.rng_for(C.SEEDS["donors"], cat)
            keep = sorted(rng.choice(files, size=min(C.DONORS_PER_CATEGORY, len(files)), replace=False))
            for f in keep:
                rel = f"{cat}/{f}"
                dst = C.DONOR_DIR / rel.lstrip("/")
                if not dst.exists():
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src / f, dst)
                rows.append({"donor_file": rel, "category": cat, "pool": pool})
            print(f"  {pool:9s} {cat:28s} {len(keep)} of {len(files)}")

    df = pd.DataFrame(rows)
    C.MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(C.MANIFEST_DIR / "donors.csv", index=False)
    C.REPORT_DIR.mkdir(parents=True, exist_ok=True)
    strips = []
    for cat, g in df.groupby("category", sort=False):
        ims = [Image.open(C.DONOR_DIR / f.lstrip("/")).convert("RGB") for f in g.donor_file.iloc[:6]]
        strips.append(W.side_by_side(ims, height=96))
    W.stack_rows(strips).save(C.REPORT_DIR / "04_donor_contact_sheet.jpg", quality=85)
    W.write_json({"per_pool": df.pool.value_counts().to_dict(), "pools": pools,
                  "per_category_cap": C.DONORS_PER_CATEGORY},
                 C.REPORT_DIR / "04_donors.json")
    print("wrote", C.MANIFEST_DIR / "donors.csv")

if __name__ == "__main__":
    main()
