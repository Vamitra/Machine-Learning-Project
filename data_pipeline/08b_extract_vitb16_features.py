# Feature extraction
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision.models import vit_b_16, ViT_B_16_Weights

# can enable for use in colab to directly reference pipeline scripts
#import sys
#sys.path.append('/content/Machine-Learning-Project/')
import config as C
from dataset import EXTRACT, WaterbirdsImages, save_features

MODEL = "vit_b16"
WEIGHTS = ViT_B_16_Weights.IMAGENET1K_V1
BATCH_SIZE = 64
WORKERS = 2
VARIANTS = ("original", "reference", "sam")
SPLITS = ("train", "val_bal", "test")

def intermediate_hook(values):
    # Capture the selected transformer activation for later concatenation
    def hook(_module, _inputs, output):
        # TorchVision blocks output (batch, seq, dim); token 0 is the CLS token
        values.append(output[:, 0].detach().float().cpu())
    return hook

def extract(model, preprocess, ds, batch_size, workers, device):
    # apply model preprocessing
    ds.transform = preprocess
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False,
                        num_workers=workers, pin_memory=device.type == "cuda")

    intermediate = []
    handle = model.encoder.layers[-2].register_forward_hook(
        intermediate_hook(intermediate)
    )

    final = []
    try:
        with torch.inference_mode():
            for images, _labels, _indices in loader:
                # Move each batch to the model device before encoding
                images = images.to(device, non_blocking=True)
                final.append(model(images).float().cpu())
    finally:
        # Remove the hook even if a batch fails
        handle.remove()

    # Combine per-batch outputs into the arrays saved by the pipeline
    return np.concatenate(final), np.concatenate(intermediate)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = vit_b_16(weights=WEIGHTS)
    model.heads = nn.Identity() # drop the ImageNet classifier, keep CLS embedding
    model.to(device).eval()
    preprocess = WEIGHTS.transforms()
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
            save_features(MODEL, ds, final, intermediate=intermediate)
            print(f"wrote {output} rows={len(ds)} dim={final.shape[1]} intermediate={intermediate.shape[1]}")

if __name__ == "__main__":
    main()
