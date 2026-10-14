import clip
import numpy as np
import torch
from torch.utils.data import DataLoader

from . import config as C
from .dataset import EXTRACT, WaterbirdsImages, save_features

MODEL = "ViT-B/16"
BATCH_SIZE = 64
WORKERS = 2
VARIANTS = ("original", "reference", "sam")
SPLITS = ("train", "val_bal", "test")


# Feature extraction

def intermediate_hook(values):
    # Capture the selected transformer activation for later concatenation
    def hook(_module, _inputs, output):
        values.append(output[0].detach().float().cpu())

    return hook

def extract(model, preprocess, ds, batch_size, workers, device):
    # Apply CLIP preprocessing and preserve dataset order during extraction
    ds.transform = preprocess
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False,
                        num_workers=workers, pin_memory=device.type == "cuda")

    intermediate = []
    handle = model.visual.transformer.resblocks[-2].register_forward_hook(
        intermediate_hook(intermediate)
    )

    final = []
    
    try:
        with torch.inference_mode():
            for images, _labels, _indices in loader:
                # Move each batch to the model device before encoding
                images = images.to(device, non_blocking=True)
                final.append(model.encode_image(images).float().cpu())
    finally:
        # Remove the hook even if a batch fails
        handle.remove()

    # Combine per-batch outputs into the arrays saved by the pipeline
    return np.concatenate(final), np.concatenate(intermediate)


# Extraction entry point

def main():
    # Load the requested CLIP model once for all variants and splits
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, preprocess = clip.load(MODEL, device=device, jit=False)
    model.eval()
    print(f"model={MODEL} device={device} features={C.FEATURES_DIR}")

    for variant in VARIANTS:
        mask_type = None if variant == "original" else variant
        splits = EXTRACT["original"] if variant == "original" else ("train",)

        for split in SPLITS:
            if split not in splits:
                continue

            # Skip variants whose source manifest has not been generated
            manifest = C.MANIFEST_DIR / f"swaps_{mask_type}_{split}.csv" if mask_type else None

            if manifest is not None and not manifest.exists():
                print(f"skip {variant}/{split}: missing {manifest}")
                continue

            # Map the user-facing variant name to its feature directory
            output = C.FEATURES_DIR / {
                "original": "original",
                "reference": "swap_reference",
                "sam": "swap_sam",
            }[variant] / f"{split}.npz"

            # Extract both final and intermediate representations for this split
            ds = WaterbirdsImages(split, mask_type=mask_type)
            final, intermediate = extract(
                model, preprocess, ds, BATCH_SIZE, WORKERS, device
            )

            # Persist the representations using the dataset metadata
            save_features("clip_vitb16", ds, final, intermediate=intermediate)
            print(f"wrote {output} rows={len(ds)} dim={final.shape[1]} intermediate={intermediate.shape[1]}")


if __name__ == "__main__":
    main()
