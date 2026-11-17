
import numpy as np
import pandas as pd
from PIL import Image

import config as C

ENCODERS = ("vit_b16", "clip_vitb16", "convnext_b", "dinov2_b")
EVAL_PARENTS = {
    "val_bal": ("val_bal", None),
    "val_sp": ("val_bal", "val_sp"),
    "test_D": ("test", "test_D"),
    "test_E": ("test", "test_E"),
    "test_E1": ("test", "test_E1"),
    "test_E2": ("test", "test_E2"),
}
REPRESENTATIONS = ("final", "intermediate")
EXTRACT = {  
    "original": ("train", "val_bal", "test"),
    "swap_reference": ("train", "val_bal"),
    "swap_sam": ("train", "val_bal"),
}


class WaterbirdsImages:
    def __init__(self, split, mask_type=None, transform=None):
        self.split, self.mask_type, self.transform = split, mask_type, transform
        if mask_type is None:
            df = pd.read_csv(C.SPLITS_DIR / f"{split}.csv")
            self.paths = [C.WATERBIRDS_DIR / f for f in df.img_filename]
            self.ids = [str(int(i)) for i in df.img_id]
        else:
            df = pd.read_csv(C.MANIFEST_DIR / f"swaps_{mask_type}_{split}.csv")
            self.paths = [C.OUT / p for p in df.path]
            self.ids = df.swap_id.astype(str).tolist()
        self.img_ids = df.img_id.astype(int).to_numpy()
        self.y = df.y.astype(int).to_numpy()

    @property
    def variant(self):
        return "original" if self.mask_type is None else f"swap_{self.mask_type}"

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        return (self.transform(img) if self.transform else img), int(self.y[i]), i


def feature_path(encoder, variant, split):
    return C.FEATURES_DIR / encoder / variant / f"{split}.npz"


def save_features(encoder, ds, final, intermediate=None):
    """final: (N, D) in dataset order. intermediate: (N, D') from the Table 1 layer (widening step W3)."""
    assert encoder in ENCODERS, f"encoder must be one of {ENCODERS}"
    assert len(final) == len(ds), "one feature row per dataset item, in dataset order"
    p = feature_path(encoder, ds.variant, ds.split)
    p.parent.mkdir(parents=True, exist_ok=True)
    extra = {} if intermediate is None else {"intermediate": np.asarray(intermediate, np.float32)}
    np.savez(p, ids=np.array(ds.ids), img_ids=ds.img_ids, y=ds.y, final=np.asarray(final, np.float32), **extra)
    return p


def load_features(encoder, variant, split, subset=None):
    """subset: e.g. 'val_sp' or 'test_E' selects rows of the parent split by img_id."""
    z = dict(np.load(feature_path(encoder, variant, split)))
    if subset is not None:
        keep = pd.read_csv(C.SPLITS_DIR / f"{subset}.csv").img_id.to_numpy()
        m = np.isin(z["img_ids"], keep)
        z = {k: v[m] for k, v in z.items()}
    return z


def load_train_features(encoder, augmentation, representation):
    """Load the original training representation, optionally with swapped augmentations."""
    base = load_features(encoder, "original", "train")

    if augmentation == "none":
        return base[representation], base["y"]

    swapped = load_features(encoder, f"swap_{augmentation}", "train")
    
    return (
        np.concatenate((base[representation], swapped[representation])),
        np.concatenate((base["y"], swapped["y"]))
    )


def load_eval_features(encoder, name, representation):
    """Resolve the requested evaluation split and representation."""
    parent, subset = EVAL_PARENTS[name]
    features = load_features(encoder, "original", parent, subset=subset)
    features["probe_features"] = features[representation]
    
    return features


def load_audit_features(encoder, mask_type):
    """Load audit features for the original validation images and their masked swaps."""
    original = {
        representation: load_eval_features(
            encoder, C.AUDIT_SPLIT, representation
        )
        for representation in REPRESENTATIONS
    }

    swapped = {
        representation: load_features(
            encoder, f"swap_{mask_type}", C.AUDIT_SPLIT
        )
        for representation in REPRESENTATIONS
    }

    for representation, features in swapped.items():
        features["probe_features"] = features[representation]

    return {
        representation: {
            "original": original[representation],
            "swapped": swapped[representation],
        }
        for representation in REPRESENTATIONS
    }


def head_manifest_path(encoder):
    """Return the path to the candidate head manifest for an encoder."""
    return C.HEADS_DIR / f"{encoder}.json"


def head_dir_path(encoder):
    """Return the path to the directory containing candidate head models for an encoder."""
    return C.HEADS_DIR / encoder

