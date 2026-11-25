from dataclasses import dataclass
import json
import pickle
from pathlib import Path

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
BALANCE_SCHEMES = ("none", "balanced", "sqrt_balanced")
AUGMENTATIONS = ("none", "reference", "sam")
PROBE_EVAL_SPLITS = ("val_bal", "val_sp", "test_D")
VAL_SPLITS = ("val_bal", "val_sp")
AUDIT_MASK_TYPES = ("reference", "sam")
AUDIT_SELECTOR_NAMES = ("audit", "audit_js")
COMPARATOR_NAMES = ("acc", "bal", "wc", "swap", "env", "mask", "wga")
SELECTOR_NAMES = AUDIT_SELECTOR_NAMES + COMPARATOR_NAMES


@dataclass(frozen=True)
class ProbeConfig:
    """Immutable configuration for a linear probe candidate."""
    pool: str
    augmentation: str
    balance: str
    regularization: float
    representation: str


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


def load_features(encoder, variant, split):
    """Load raw npz feature archive for an encoder, variant, and parent split."""
    return dict(np.load(feature_path(encoder, variant, split)))


def slice_split_features(raw_features, subset=None, representations=REPRESENTATIONS):
    """Slice raw npz features to an optional split subset and build per-representation views."""
    single_rep = isinstance(representations, str)
    rep_list = (representations,) if single_rep else tuple(representations)

    if subset is not None:
        keep = pd.read_csv(C.SPLITS_DIR / f"{subset}.csv").img_id.to_numpy()
        mask = np.isin(raw_features["img_ids"], keep)
        img_ids = raw_features["img_ids"][mask]
        y = raw_features["y"][mask].astype(int)
        sliced = {
            rep: {
                "img_ids": img_ids,
                "y": y,
                "probe_features": raw_features[rep][mask],
            }
            for rep in rep_list
        }
    else:
        img_ids = raw_features["img_ids"]
        y = raw_features["y"].astype(int)
        sliced = {
            rep: {
                "img_ids": img_ids,
                "y": y,
                "probe_features": raw_features[rep],
            }
            for rep in rep_list
        }

    return sliced[representations] if single_rep else sliced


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


def load_eval_features(encoder, splits, representations=REPRESENTATIONS):
    single_split = isinstance(splits, str)
    split_names = [splits] if single_split else list(splits)

    by_parent = {}
    
    for name in split_names:
        parent, subset = EVAL_PARENTS[name]
        by_parent.setdefault(parent, []).append((name, subset))

    results = {}
    
    for parent, children in by_parent.items():
        raw = load_features(encoder, "original", parent)
        
        for name, subset in children:
            results[name] = slice_split_features(raw, subset=subset, representations=representations)

    return results[splits] if single_split else results


def load_val_and_swap_features(encoder, val_split, audit_mask_type, representations=REPRESENTATIONS):
    """Load validation and swapped audit features once, with precomputed swap-to-original indices."""
    parent, subset = EVAL_PARENTS[val_split]
    orig_npz = load_features(encoder, "original", parent)
    swap_npz = load_features(encoder, f"swap_{audit_mask_type}", parent)

    original = slice_split_features(orig_npz, subset=subset, representations=representations)
    swapped = slice_split_features(swap_npz, subset=subset, representations=representations)

    orig_idx_by_rep = {}
    
    for rep in representations:
        id_to_idx = {int(img_id): idx for idx, img_id in enumerate(original[rep]["img_ids"])}
        
        try:
            orig_idx_by_rep[rep] = np.array(
                [id_to_idx[int(img_id)] for img_id in swapped[rep]["img_ids"]],
                dtype=int,
            )
        except KeyError as error:
            raise ValueError("Audit swaps contain an unknown validation img_id") from error

    return original, swapped, orig_idx_by_rep


def load_head_bundle(encoder, pool=None):
    """Load candidate heads persisted by 09_linear_probe.py, optionally filtered by pool."""
    manifest_path = head_manifest_path(encoder)
    
    if not manifest_path.exists():
        raise FileNotFoundError(f"Saved heads not found: {manifest_path}.")

    manifest = json.loads(manifest_path.read_text())
    
    if pool is not None:
        manifest = [entry for entry in manifest if entry["config"]["pool"] == pool]
        
        if not manifest:
            raise ValueError(f"No candidates found for pool '{pool}' in {manifest_path}.")

    head_dir = head_dir_path(encoder)

    for entry in manifest:
        entry["config"] = ProbeConfig(**entry["config"])
        with (head_dir / entry["model"]).open("rb") as handle:
            entry["model"] = pickle.load(handle)

    return manifest


def head_manifest_path(encoder):
    """Return the path to the candidate head manifest for an encoder."""
    return C.HEADS_DIR / f"{encoder}.json"


def head_dir_path(encoder):
    """Return the path to the directory containing candidate head models for an encoder."""
    return C.HEADS_DIR / encoder


def load_group_map():
    """Load img_id to group mapping from the evaluation groups assignment file."""
    groups_path = C.SPLITS_DIR / "groups_EVAL_ONLY.csv"
    if not groups_path.exists():
        raise FileNotFoundError(f"Missing evaluation groups file: {groups_path}")
    df = pd.read_csv(groups_path)[["img_id", "group"]]

    return dict(zip(df["img_id"], df["group"]))


def report_dir_path(encoder, val_split=C.AUDIT_SPLIT, audit_mask_type=C.AUDIT_MASK_TYPE):
    """Return path to report directory for a specific encoder and evaluation configuration."""
    return C.REPORT_DIR / encoder / val_split / audit_mask_type


def audit_candidates_path(encoder, val_split=C.AUDIT_SPLIT, audit_mask_type=C.AUDIT_MASK_TYPE):
    """Return path to per-candidate audit metrics CSV from 10_audit.py."""
    return report_dir_path(encoder, val_split, audit_mask_type) / "candidates.csv"


def load_candidate_audit_metrics(encoder, val_split=C.AUDIT_SPLIT, audit_mask_type=C.AUDIT_MASK_TYPE):
    """Load per-candidate audit metrics from 10_audit.py candidates.csv."""
    path = audit_candidates_path(encoder, val_split, audit_mask_type)

    if not path.exists():
        raise FileNotFoundError(
            f"Candidates file not found: {path}. Run 10_audit.py first."
        )

    df = pd.read_csv(path)

    return [
        {
            "index": int(row["index"]),
            "val_bal_acc": float(row["val_bal_acc"]),
            "audit_sflip": float(row["audit_sflip"]),
            "audit_sjs": float(row["audit_sjs"]),
        }
        for _, row in df.iterrows()
    ]


def audit_selections_path(encoder, val_split=C.AUDIT_SPLIT, audit_mask_type=C.AUDIT_MASK_TYPE):
    """Return path to candidate selections JSON from 10_audit.py."""
    return report_dir_path(encoder, val_split, audit_mask_type) / "selections.json"


def load_selections(encoder, val_split=C.AUDIT_SPLIT, audit_mask_type=C.AUDIT_MASK_TYPE):
    """Load selections JSON payload from 10_audit.py."""
    path = audit_selections_path(encoder, val_split, audit_mask_type)

    if not path.exists():
        raise FileNotFoundError(
            f"Selections file not found: {path}. Run 10_audit.py first."
        )

    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    raw_selections = data["selections"]

    selections_map = {
        name: (
            int(item["selected_index"]),
            item["score_name"],
            float(item["score_value"]),
        )
        for name, item in raw_selections.items()
    }
    
    val_bal_accs = {
        name: float(item.get("val_bal_acc", 0.0))
        for name, item in raw_selections.items()
    }

    return selections_map, val_bal_accs


def load_selection_mask_counts(encoder, val_split=C.AUDIT_SPLIT, audit_mask_type=C.AUDIT_MASK_TYPE):
    """Load per-selector mask counts and shared pool mask cost from selections.json."""
    path = audit_selections_path(encoder, val_split, audit_mask_type)

    if not path.exists():
        raise FileNotFoundError(
            f"Selections file not found: {path}. Run 10_audit.py first."
        )

    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    mask_counts = {
        name: int(item["mask_count"])
        for name, item in data["selections"].items()
    }
    
    pool_mask_count = int(data["pool_mask_count"])

    return mask_counts, pool_mask_count


def audit_eval_summary_path(encoder, val_split=C.AUDIT_SPLIT, audit_mask_type=C.AUDIT_MASK_TYPE):
    """Return path to evaluation summary JSON from 11_heldout_eval.py."""
    return report_dir_path(encoder, val_split, audit_mask_type) / "eval_summary.json"


def load_eval_summary(encoder, val_split=C.AUDIT_SPLIT, audit_mask_type=C.AUDIT_MASK_TYPE):
    """Load evaluation summary JSON from 11_heldout_eval.py."""
    path = audit_eval_summary_path(encoder, val_split, audit_mask_type)
    
    if not path.exists():
        raise FileNotFoundError(
            f"Evaluation summary file not found: {path}. Run 11_heldout_eval.py first."
        )

    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    return data
