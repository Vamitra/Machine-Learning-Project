import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.transforms import InterpolationMode

import config as C
from dataset import EXTRACT, WaterbirdsImages, save_features

ENCODER = "dinov2_b"
BLOCK8_INDEX = 7
FINAL_BLOCK_INDEX = 11


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=tuple(EXTRACT), required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    if args.split not in EXTRACT[args.variant]:
        raise ValueError(f"{args.variant} does not include split {args.split}")

    mask_type = None if args.variant == "original" else args.variant.replace("swap_", "")
    ds = WaterbirdsImages(
        args.split,
        mask_type=mask_type,
        transform=transforms.Compose([
            transforms.Resize(256, interpolation=InterpolationMode.BICUBIC),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225),
            ),
        ]),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading DINOv2 ViT-B/14 on {device}")
    model = torch.hub.load(
        "facebookresearch/dinov2",
        "dinov2_vitb14",
        pretrained=True,
    )
    model.requires_grad_(False)
    model.eval().to(device)

    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=(device.type == "cuda"),
    )
    final_features = []
    block8_features = []

    with torch.inference_mode():
        for step, (images, _labels, _indices) in enumerate(loader, start=1):
            images = images.to(device, non_blocking=(device.type == "cuda"))
            outputs = model.get_intermediate_layers(
                images,
                n=[BLOCK8_INDEX, FINAL_BLOCK_INDEX],
                return_class_token=True,
                norm=True,
            )
            block8_features.append(outputs[0][1].float().cpu().numpy())
            final_features.append(outputs[1][1].float().cpu().numpy())

            if step % 25 == 0 or step == len(loader):
                print(f"{min(step * args.batch_size, len(ds))}/{len(ds)} images")

    final_features = np.concatenate(final_features, axis=0)
    block8_features = np.concatenate(block8_features, axis=0)

    if final_features.shape != (len(ds), 768):
        raise ValueError(f"Unexpected final feature shape: {final_features.shape}")

    saved = save_features(
        ENCODER,
        ds,
        final_features,
        intermediate=block8_features,
    )
    print(f"Saved {len(ds)} rows to {saved}")


if __name__ == "__main__":
    main()
