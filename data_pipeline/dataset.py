from dataclasses import dataclass
import json
import pickle
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from PIL import Image

import config as C
from wbcommon import write_csv, write_json

ENCODERS = ("vit_b16", "clip_vitb16", "convnext_b", "dinov2_b")
EVAL_PARENTS = {
    "val_bal": ("val_bal", None),
    "val_sp": ("val_bal", "val_sp"),
    "test_D": ("test", "test_D"),
    "test_E": ("test", "test_E"),
    "test_E1": ("test", "test_E1"),
    "test_E2": ("test", "test_E2"),
}
M3_MASK_TYPES = ("box", "dilate_090", "dilate_080", "dilate_070", "dilate_060",
                 "erode_090", "erode_080", "erode_070", "erode_060")

REPRESENTATIONS = ("final", "intermediate")
EXTRACT = {
    "original": ("train", "val_bal", "test"),
    "swap_reference": ("train", "val_bal"),
    "swap_sam": ("train", "val_bal"),
    **{f"swap_{m}": ("val_bal",) for m in M3_MASK_TYPES},
}
BALANCE_SCHEMES = ("none", "balanced", "sqrt_balanced")
AUGMENTATIONS = ("none", "reference", "sam")
PROBE_EVAL_SPLITS = ("val_bal", "val_sp", "test_D")
VAL_SPLITS = ("val_bal", "val_sp")
AUDIT_MASK_TYPES = ("reference", "sam") + M3_MASK_TYPES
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


@dataclass(frozen=True)
class AuditConfig:
    """Immutable configuration for an audit or evaluation run."""
    encoder: str
    val_split: str = C.AUDIT_SPLIT
    audit_mask_type: str = C.AUDIT_MASK_TYPE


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


def load_val_and_swap_features(
    cfg: AuditConfig,
    representations=REPRESENTATIONS,
):
    """Load validation and swapped audit features once, with precomputed swap-to-original indices."""
    parent, subset = EVAL_PARENTS[cfg.val_split]
    orig_npz = load_features(cfg.encoder, "original", parent)
    swap_npz = load_features(cfg.encoder, f"swap_{cfg.audit_mask_type}", parent)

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


def report_dir_path(cfg: AuditConfig) -> Path:
    """Return path to report directory for an audit configuration."""
    return C.REPORT_DIR / cfg.encoder / cfg.val_split / cfg.audit_mask_type


def report_file_path(cfg: AuditConfig, filename: str) -> Path:
    """Return path to a report file for an audit configuration."""
    return report_dir_path(cfg) / filename


def save_report_json(data: Any, cfg: AuditConfig, filename: str) -> Path:
    """Write a JSON report file for an audit configuration."""
    path = report_file_path(cfg, filename)
    write_json(data, path)

    return path


def save_report_csv(df: pd.DataFrame, cfg: AuditConfig, filename: str) -> Path:
    """Write a CSV report file for an audit configuration."""
    path = report_file_path(cfg, filename)
    write_csv(df, path)

    return path


def load_report_json(cfg: AuditConfig, filename: str) -> Dict[str, Any]:
    """Load a JSON report file for an audit configuration."""
    path = report_file_path(cfg, filename)

    if not path.exists():
        raise FileNotFoundError(f"Report file not found: {path}.")

    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    return data


def load_report_csv(cfg: AuditConfig, filename: str) -> pd.DataFrame:
    """Load a CSV report file for an audit configuration."""
    path = report_file_path(cfg, filename)

    if not path.exists():
        raise FileNotFoundError(f"Report file not found: {path}.")

    return pd.read_csv(path)
