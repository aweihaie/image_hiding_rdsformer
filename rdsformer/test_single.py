import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.utils import save_image

import config
from training import profile_model
from critic import calculate_mae, calculate_psnr_skimage, calculate_rmse, calculate_ssim_skimage


class ImageFolderDataset(Dataset):
    """Load sorted RGB images with center cropping and zero padding for small images."""

    def __init__(self, folder, image_size):
        folder = Path(folder)
        if not folder.is_dir():
            raise FileNotFoundError(f"Image folder does not exist: {folder}")
        extensions = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff', '.webp'}
        self.files = sorted(
            (path for path in folder.rglob('*') if path.is_file() and path.suffix.lower() in extensions),
            key=lambda path: path.relative_to(folder).as_posix(),
        )
        if not self.files:
            raise ValueError(f"No images found in: {folder}")
        self.transform = transforms.Compose([
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
        ])

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        with Image.open(self.files[index]) as image:
            return self.transform(image.convert('RGB'))


def load_model(args, checkpoint=None):
    from model import RDSFormerInputOnly

    model_path = checkpoint or args.load_path(1)
    if not model_path.is_file():
        raise FileNotFoundError(f"Single-image checkpoint not found: {model_path}")
    state = torch.load(model_path, map_location="cpu", weights_only=True)
    if state.get("num_secret", 1) != 1:
        raise ValueError(f"Expected a single-image checkpoint: {model_path}")
    model = RDSFormerInputOnly(
        img_resolution=args.image_size_test_single,
        use_model=args.model_variant,
        output_act=args.output_act,
    )

    model.encoder.load_state_dict(state['encoder'], strict=True)
    model.decoder.load_state_dict(state['decoder'], strict=True)
    del state
    print(f"Loaded {args.model_variant} from {model_path}")
    return model.to(args.device).eval()


def image_metrics(reference, prediction):
    return (calculate_psnr_skimage(reference, prediction),
            calculate_ssim_skimage(reference, prediction),
            calculate_rmse(reference, prediction),
            calculate_mae(reference, prediction))


@torch.no_grad()
def evaluate(model, cover_loader, secret_loader, output_dir, device):
    for name in ('stego', 'secret_rev', 'cover_residual_x20', 'secret_residual_x20'):
        (output_dir / name).mkdir(parents=True, exist_ok=True)

    scores = []
    metric_names = ('PSNR_Y', 'SSIM', 'RMSE', 'MAE')
    with (output_dir / 'metrics.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        columns = [f'{name}_{role}' for role in ('cover', 'secret') for name in metric_names]
        writer.writerow(['pair_index', 'cover_file', 'secret_file', *columns])

        for i, (cover, secret) in enumerate(zip(cover_loader, secret_loader)):
            stego, _, _ = model._hide(cover.to(device), secret.to(device))
            recovered, _ = model.extract(stego)


            stego = stego.clamp(0, 1).cpu()
            recovered = recovered.clamp(0, 1).cpu()
            cover_scores = image_metrics(cover, stego)
            secret_scores = image_metrics(secret, recovered)
            scores.append((cover_scores, secret_scores))
            writer.writerow([i, cover_loader.dataset.files[i].name, secret_loader.dataset.files[i].name,
                             *cover_scores, *secret_scores])

            cover_residual = ((stego - cover).abs() * 20).clamp(0, 1)
            secret_residual = ((recovered - secret).abs() * 20).clamp(0, 1)
            filename = f'{i:05d}.png'
            save_image(stego, output_dir / 'stego' / filename)
            save_image(recovered, output_dir / 'secret_rev' / filename)
            save_image(cover_residual, output_dir / 'cover_residual_x20' / filename)
            save_image(secret_residual, output_dir / 'secret_residual_x20' / filename)

            print(f"[{output_dir.name}] {i + 1}/{len(cover_loader)}", flush=True)

    print(f"\n{output_dir.name} total result:")
    cover_mean, secret_mean = np.mean(scores, axis=0)
    for name, x, y in zip(metric_names, cover_mean, secret_mean):
        print(f"{name}_cover:{x:.6f}  {name}_secret:{y:.6f}")


def main():
    args = config.Args()
    parser = argparse.ArgumentParser(description="Evaluate single-image hiding")
    parser.add_argument("--data-dir", type=Path, default=args.data_dir, help="Folder containing cover/ and secret/")
    parser.add_argument("--checkpoint", type=Path, help="Final or intermediate single-image checkpoint")
    parser.add_argument("--output-dir", type=Path, default=args.result_dir(1))
    options = parser.parse_args()
    image_size = args.image_size_test_single
    data_root = options.data_dir
    cover_dataset = ImageFolderDataset(data_root / 'cover', image_size)
    secret_dataset = ImageFolderDataset(data_root / 'secret', image_size)
    if len(cover_dataset) != len(secret_dataset):
        raise ValueError(
            f"Cover/secret image counts must match: {len(cover_dataset)} vs {len(secret_dataset)}"
        )
    cover_loader = DataLoader(cover_dataset, batch_size=1, shuffle=False, num_workers=0)
    secret_loader = DataLoader(secret_dataset, batch_size=1, shuffle=False, num_workers=0)
    print(f"Testing {len(cover_dataset)} pairs from {data_root}, image size: {image_size}")

    model = load_model(args, options.checkpoint)
    profile_model(model, image_size, args.device)
    output_dir = options.output_dir
    print(f"Device: {args.device}")
    evaluate(model, cover_loader, secret_loader, output_dir, args.device)
    print(f"Results saved to {output_dir}")


if __name__ == '__main__':
    main()
