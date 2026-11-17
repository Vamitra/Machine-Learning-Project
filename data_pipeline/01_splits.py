import numpy as np
import pandas as pd
import config as C
import wbcommon as W


def check(name, df):
    got = W.group_counts(df)
    expected = C.EXPECTED_COUNTS[name]
    ok = got == expected
    print(f"  {name:8s} {got}  expected {expected}  {'OK' if ok else 'MISMATCH'}")
    return ok

def proportional_subsample(val, train, seed):
    p = np.array(W.group_counts(train)) / len(train)
    avail = np.array(W.group_counts(val))
    n_total = int(np.floor(min(avail / p)))
    target = np.round(p * n_total).astype(int)
    assert (target <= avail).all()
    rng = W.rng_for(seed)
    picks = [rng.choice(val.index[val.group == g].to_numpy(), size=t, replace=False)
             for g, t in enumerate(target)]
    return val.loc[np.sort(np.concatenate(picks))]

def design_eval(test, frac, seed):
    rng = W.rng_for(seed)
    d_idx = []
    for g in range(4):
        idx = test.index[test.group == g].to_numpy()
        d_idx.append(rng.choice(idx, size=int(round(frac * len(idx))), replace=False))
    d_idx = np.sort(np.concatenate(d_idx))
    return test.loc[d_idx], test.drop(index=d_idx)

def main():
    md = W.load_metadata()
    splits = {"train": md[md.split == 0], "val_bal": md[md.split == 1], "test": md[md.split == 2]}
    splits["val_sp"] = proportional_subsample(splits["val_bal"], splits["train"], C.SEEDS["v_sp"])
    splits["test_D"], splits["test_E"] = design_eval(splits["test"], C.DESIGN_FRAC, C.SEEDS["design_eval"])
    splits["test_E1"], splits["test_E2"] = design_eval(splits["test_E"], C.EVAL_FRAC, C.SEEDS["eval_halves"])

    print("group counts (landbird-land, landbird-water, waterbird-land, waterbird-water):")
    all_ok = all([check(n, splits[n]) for n in C.EXPECTED_COUNTS])
    assert set(splits["test_D"].img_id).isdisjoint(splits["test_E"].img_id)
    assert set(splits["val_sp"].img_id) <= set(splits["val_bal"].img_id)
    assert set(splits["test_E1"].img_id).isdisjoint(splits["test_E2"].img_id)
    assert set(splits["test_E1"].img_id) | set(splits["test_E2"].img_id) == set(splits["test_E"].img_id)

    C.SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for name, df in splits.items():
        path = C.SPLITS_DIR / f"{name}.csv"
        df[["img_id", "img_filename", "y"]].to_csv(path, index=False)
        hashes[name] = W.sha256_file(path)
    gpath = C.SPLITS_DIR / "groups_EVAL_ONLY.csv"
    md[["img_id", "y", "place", "group"]].to_csv(gpath, index=False)
    hashes["groups_EVAL_ONLY"] = W.sha256_file(gpath)

    W.write_json({"counts_ok": all_ok, "sha256_16": hashes,
                  "counts": {n: W.group_counts(d) for n, d in splits.items()},
                  "seeds": {k: C.SEEDS[k] for k in ("v_sp", "design_eval", "eval_halves") if k in C.SEEDS}},
                 C.SPLITS_DIR / "SPLITS_INFO.json")
    print("wrote", C.SPLITS_DIR, "| hashes:", hashes)
    if not all_ok:
        raise SystemExit("Counts differ from Table 2: stop and check...")

if __name__ == "__main__":
    main()
