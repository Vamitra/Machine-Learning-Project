import argparse

import numpy as np
import torch
from torch.utils.data import DataLoader
import config as C
from dataset import EXTRACT, WaterbirdsImages, save_features

VARIANTS = tuple(EXTRACT)
SPLITS = ("train", "val_bal", "test")
WORKERS = 2

# Feature extraction

def intermediate_hook(values, selector):
    # Capture the selected transformer activation for later concatenation
    def hook(_module, _inputs, output):
        values.append(selector(output).detach().float().cpu())

    return hook

def extract_hooked(encoder, ds, batch_size, workers, device):
    # Apply model preprocessing and preserve dataset order during extraction
    preprocess = encoder["preprocess"]
    ds.transform = preprocess
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False,
                        num_workers=workers, pin_memory=device.type == "cuda")
    
    final = []
    intermediate = []
    
    intermediate_module = encoder["module"]
    handle = intermediate_module.register_forward_hook(
        intermediate_hook(intermediate, encoder["selector"])
    )
    
    try:
        with torch.inference_mode():
            for images, _labels, _indices in loader:
                # Move each batch to the model device before encoding
                images = images.to(device, non_blocking=True)
                final.append(encoder["encode"](images).float().cpu())
    finally:
        # Remove the hook even if a batch fails
        handle.remove()

    # Combine per-batch outputs into the arrays saved by the pipeline
    return np.concatenate(final), np.concatenate(intermediate)

def extract_dinov2(encoder, ds, batch_size, workers, device):
    # Apply ImageNet preprocessing and preserve dataset order during extraction
    model = encoder["model"]
    preprocess = encoder["preprocess"]
    ds.transform = preprocess
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False,
                        num_workers=workers, pin_memory=device.type == "cuda")
    
    final = []
    intermediate = []
    
    with torch.inference_mode():
        for images, _labels, _indices in loader:
            # Move each batch to the model device before encoding
            images = images.to(device, non_blocking=True)
            outputs = model.get_intermediate_layers(
                images, n=[7, 11], return_class_token=True, norm=True
            )
            intermediate.append(outputs[0][1].float().cpu())
            final.append(outputs[1][1].float().cpu())

    # Combine per-batch outputs into the arrays saved by the pipeline
    return np.concatenate(final), np.concatenate(intermediate)

# Loading encoders

def load_clip(device):
    import clip

    model, preprocess = clip.load("ViT-B/16", device=device, jit=False)
    model.eval()
    
    return {
        "model": model,
        "preprocess": preprocess,
        "module": model.visual.transformer.resblocks[-2],
        "selector": lambda output: output[0],
        "encode": model.encode_image,
    }

def load_vit_b16(device):
    import torch.nn as nn
    from torchvision.models import ViT_B_16_Weights, vit_b_16

    weights = ViT_B_16_Weights.IMAGENET1K_V1
    model = vit_b_16(weights=weights)
    model.heads = nn.Identity()
    model.to(device).eval()
    
    return {
        "model": model,
        "preprocess": weights.transforms(),
        "module": model.encoder.layers[-2],
        "selector": lambda output: output[:, 0],
        "encode": model,
    }

def load_dinov2(device):
    from torchvision import transforms
    from torchvision.transforms import InterpolationMode

    model = torch.hub.load(
        "facebookresearch/dinov2", "dinov2_vitb14", pretrained=True
    )
    model.requires_grad_(False)
    model.eval().to(device)
    preprocess = transforms.Compose([
        transforms.Resize(256, interpolation=InterpolationMode.BICUBIC),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
        ),
    ])
    
    return {"model": model, "preprocess": preprocess}

def load_convnext_b(device):
    import torch.nn as nn
    from torchvision.models import ConvNeXt_Base_Weights, convnext_base

    weights = ConvNeXt_Base_Weights.IMAGENET1K_V1
    model = convnext_base(weights=weights)
    model.classifier[2] = nn.Identity()  
    model.to(device).eval()

    return {
        "model": model,
        "preprocess": weights.transforms(),
        "module": model.features[5],                          
        "selector": lambda output: output.mean(dim=(2, 3)),  
        "encode": model,
    }


ENCODERS = {
    "clip_vitb16": {
        "batch_size": 64,
        "load": load_clip,
        "extract": extract_hooked,
    },
    "vit_b16": {
        "batch_size": 64,
        "load": load_vit_b16,
        "extract": extract_hooked,
    },
    "dinov2_b": {
        "batch_size": 16,
        "load": load_dinov2,
        "extract": extract_dinov2,
    },
    "convnext_b": {
        "batch_size": 64,
        "load": load_convnext_b,
        "extract": extract_hooked,
    },
}

def main():
    parser = argparse.ArgumentParser(description="Extract frozen encoder features")
    #parser.add_argument("--encoder", choices=tuple(ENCODERS), required=True)
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    args = parser.parse_args()

    # Load the requested encoder once for all variants and splits
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder_name = args.encoder
    settings = ENCODERS[encoder_name]
    encoder = settings["load"](device)
    batch_size = settings["batch_size"]
    print(f"model={encoder_name} device={device} features={C.FEATURES_DIR}")

    for variant in args.variants:
        mask_type = None if variant == "original" else variant.removeprefix("swap_")

        for split in SPLITS:
            if split not in EXTRACT[variant]:
                continue

            # Skip variants whose source manifest has not been generated
            manifest = (C.MANIFEST_DIR / f"swaps_{mask_type}_{split}.csv"
                        if mask_type else None)

            if manifest is not None and not manifest.exists():
                print(f"skip {variant}/{split}: missing {manifest}")
                continue

            # Extract both final and intermediate representations for this split
            ds = WaterbirdsImages(split, mask_type=mask_type)

            final, intermediate = settings["extract"](
                encoder, ds, batch_size, WORKERS, device
            )

            # Persist the representations using the dataset metadata
            saved = save_features(
                encoder_name, ds, final, intermediate=intermediate
            )
            print(f"wrote {saved} rows={len(ds)} dim={final.shape[1]} "
                  f"intermediate={intermediate.shape[1]}")

if __name__ == "__main__":
    main()
