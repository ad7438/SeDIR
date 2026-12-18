"""Run the released SeDIR checkpoint on images."""
import argparse
from pathlib import Path
import random

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torchvision import transforms

from model.diff import CondGaussianDiffusion
from model.rsdi_net import net


TEST_COUNTS = {"CAMO": 250, "COD10K": 2026, "NC4K": 4121}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}
IMAGE_TRANSFORM = transforms.Compose([
    transforms.Resize((448, 448)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def list_images(directory):
    if not directory.is_dir():
        raise ValueError(f"Image directory does not exist: {directory}")
    images = sorted(p for p in directory.iterdir()
                    if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
    if not images:
        raise ValueError(f"No supported images in {directory}")
    return images


def output_pairs(args):
    if args.data_root:
        pairs = []
        for dataset, count in TEST_COUNTS.items():
            images = list_images(args.data_root / dataset / "Image")
            if len(images) != count:
                raise ValueError(f"{dataset}: expected {count} images, found {len(images)}")
            pairs.extend((p, args.output_dir / dataset / f"{p.stem}.png") for p in images)
    else:
        images = [args.image] if args.image else list_images(args.image_dir)
        pairs = [(p, args.output_dir / f"{p.stem}.png") for p in images]
    destinations = [target for _, target in pairs]
    if len(set(destinations)) != len(destinations):
        raise ValueError("Multiple input images have the same output filename")
    for image, target in pairs:
        if not image.is_file():
            raise ValueError(f"Image does not exist: {image}")
        if target.exists():
            raise ValueError(f"Output already exists: {target}. Select a new output directory.")
    return pairs


def load_model(path, device):
    state = torch.load(path, map_location="cpu", weights_only=True)["model_state_dict"]
    diffusion = CondGaussianDiffusion(
        model=net(backbone_weights_path=None), image_size=448, channels=1,
        cond_channels=3, noise_d=81, num_sample_steps=1, pred_objective="x0",
        loss_type="model.loss.structure_loss",
    )
    diffusion.load_state_dict(state, strict=True)
    return diffusion.to(device).eval()


def seed_inference(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


@torch.inference_mode()
def run(pairs, model, device):
    for image_path, target in pairs:
        with Image.open(image_path) as source:
            rgb = source.convert("RGB")
            size = (rgb.height, rgb.width)
            image = IMAGE_TRANSFORM(rgb).unsqueeze(0).to(device)
        probability = model.sample(image)
        if not torch.isfinite(probability).all():
            raise RuntimeError(f"Non-finite prediction for {image_path}")
        resized = F.interpolate(probability, size=size, mode="bilinear", align_corners=False)
        mask = (resized[0, 0] > 0.5).to(torch.uint8).mul(255).cpu().numpy()
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as out:
            Image.fromarray(mask).save(out, format="PNG")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--image", type=Path)
    inputs.add_argument("--image-dir", type=Path)
    inputs.add_argument("--data-root", type=Path, help="Root containing CAMO, COD10K, and NC4K")
    args = parser.parse_args()
    try:
        pairs = output_pairs(args)
        device = torch.device(args.device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable. Use CUDA-enabled PyTorch or --device cpu.")
    except ValueError as exc:
        parser.error(str(exc))
    model = load_model(args.checkpoint, device)
    seed_inference(args.seed)
    run(pairs, model, device)
    print(f"Saved {len(pairs)} prediction masks to {args.output_dir}")


if __name__ == "__main__":
    main()
