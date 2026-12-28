import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.utils import save_image
from natsort import natsorted

import config
from critic import (
    calculate_psnr_skimage, calculate_ssim_skimage,
    calculate_mae, calculate_rmse,
)
from model import IHEMD_IMAGE_CHANNELS, RDSFormerInputOnly


class COCOTestDataset(Dataset):
    def __init__(self, folder, image_size, group_size):
        folder = Path(folder)
        if not folder.is_dir():
            raise FileNotFoundError(f'Image folder does not exist: {folder}')
        extensions = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff', '.webp'}
        self.files = natsorted(
            [p for p in folder.rglob('*') if p.is_file() and p.suffix.lower() in extensions],
            key=lambda p: p.relative_to(folder).as_posix(),
        )
        if len(self.files) < group_size:
            raise ValueError(f'At least {group_size} images are required in {folder}, found {len(self.files)}.')
        self.transform = transforms.Compose([
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
        ])

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        with Image.open(self.files[index]) as image:
            return self.transform(image.convert('RGB'))


def load_model(args, checkpoint, num_secret=None):
    """Read the secret count from a final or intermediate training checkpoint."""
    if not checkpoint.is_file():
        raise FileNotFoundError(f'Multi-image checkpoint not found: {checkpoint}')
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if 'num_secret' not in state:
        raise ValueError(f'{checkpoint} has no num_secret. Expected a train_multiple.py checkpoint.')
    count = state['num_secret']
    if not isinstance(count, int) or count < 2:
        raise ValueError(f'Invalid num_secret in {checkpoint}: {count}')
    if num_secret is not None and count != num_secret:
        raise ValueError(f'Checkpoint contains {count} secrets per cover, requested {num_secret}.')

    in_channels = state['encoder']['embedding.weight'].shape[1]
    out_channels = state['decoder']['output_proj.weight'].shape[0]
    if (in_channels, out_channels) != ((count + 1) * IHEMD_IMAGE_CHANNELS, count * IHEMD_IMAGE_CHANNELS):
        raise ValueError(f'Inconsistent checkpoint for {count} secrets: '
                         f'encoder input={in_channels}, decoder output={out_channels}.')

    model = RDSFormerInputOnly(
        img_resolution=args.image_size_test_multiple,
        use_model=args.model_variant,
        output_act=args.output_act,
        num_secret=count,
        clamp_before_decode=(args.norm_train == 'clamp'),
    )
    for name, network in [('encoder', model.encoder), ('decoder', model.decoder)]:
        weights = {key: value for key, value in state[name].items()
                   if key.rsplit('.', 1)[-1] not in ('total_ops', 'total_params')}
        network.load_state_dict(weights, strict=True)
    print(f'Loaded {args.model_variant} from {checkpoint} ({count} secrets per cover).')
    return model.to(args.device).eval()


def hide_and_recover(model, images):
    """Pack one ordered group and return RGB outputs in the original order."""
    cover = images[:1]
    secrets = images[1:].reshape(1, model.num_secret * 3, *images.shape[-2:])

    stego, _, _ = model._hide(cover, secrets)
    recovered, _ = model.extract(stego)
    recovered = recovered.reshape(model.num_secret, 3, *images.shape[-2:])
    return torch.cat([stego, recovered], dim=0).clamp(0, 1)


def evaluate_image(reference, recovered):
    """Evaluate exactly one RGB image; retain its batch dimension."""
    if reference.shape != recovered.shape or reference.shape[0] != 1:
        raise ValueError('Metrics require matching single-image batches.')
    return {
        'PSNR_Y': float(calculate_psnr_skimage(reference, recovered)),
        'SSIM': float(calculate_ssim_skimage(reference, recovered)),
        'MAE': float(calculate_mae(reference, recovered)),
        'RMSE': float(calculate_rmse(reference, recovered)),
    }


def main():
    args = config.Args()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=args.data_dir / 'COCO' / 'val2017')
    parser.add_argument('--output-dir', type=Path, help='Directory for per-group PNGs and metrics')
    parser.add_argument('--checkpoint', type=Path, help='Final or intermediate multi-image checkpoint')
    parser.add_argument('--num-secret', type=int, help='Number of secrets per cover (at least 2)')
    options = parser.parse_args()
    if options.num_secret is not None and options.num_secret < 2:
        parser.error('--num-secret must be at least 2')

    if options.checkpoint is None:
        count = options.num_secret or args.num_secret
        if count < 2:
            parser.error("Multi-image testing requires num_secret >= 2")
        options.checkpoint = args.load_path(count)
        options.num_secret = count
    model = load_model(args, options.checkpoint, options.num_secret)
    num_secret = model.num_secret
    group_size = num_secret + 1
    if options.output_dir is None:
        options.output_dir = args.result_dir(num_secret)

    dataset = COCOTestDataset(options.data_dir, args.image_size_test_multiple, group_size)
    group_count, remainder = divmod(len(dataset), group_size)
    print(f'Images: {len(dataset)}, groups: {group_count}, size: {args.image_size_test_multiple}', flush=True)
    if remainder:
        print(f'Skipping the last {remainder} images (incomplete group).', flush=True)
    loader = DataLoader(dataset, batch_size=group_size, shuffle=False, num_workers=0, drop_last=True)

    options.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = options.output_dir / 'metrics.csv'
    fields = ['group', 'role', 'filename', 'PSNR_Y', 'SSIM', 'MAE', 'RMSE']
    roles = ['cover'] + [f'secret{i}' for i in range(1, group_size)]
    results = {role: [] for role in roles}
    with csv_path.open('w', newline='', encoding='utf-8-sig') as handle, torch.no_grad():
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for group_index, originals in enumerate(loader):
            outputs = hide_and_recover(model, originals.to(args.device)).cpu()
            group_dir = options.output_dir / f'group_{group_index + 1:05d}'
            group_dir.mkdir(parents=True, exist_ok=True)
            # Visualize absolute error before PNG quantization; clip to display range.
            residuals = ((outputs - originals).abs() * 5).clamp(0, 1)
            save_image(outputs[0], group_dir / 'steg.png')
            save_image(residuals[0], group_dir / 'steg_residual_x5.png')
            for secret_index in range(1, group_size):
                save_image(outputs[secret_index], group_dir / f'secret{secret_index}_recovered.png')
                save_image(residuals[secret_index], group_dir / f'secret{secret_index}_residual_x5.png')
            print(f'Group {group_index + 1}/{group_count}:', flush=True)
            for position, role in enumerate(roles):
                metrics = evaluate_image(originals[position:position+1], outputs[position:position+1])
                filename = dataset.files[group_index * group_size + position].relative_to(options.data_dir).as_posix()
                writer.writerow(dict(group=group_index + 1, role=role, filename=filename, **metrics))
                results[role].append(metrics)
                print(f'  {role} ({filename}): ' + ', '.join(f'{key}={value:.6f}' for key, value in metrics.items()), flush=True)
            handle.flush()

    summary_path = options.output_dir / 'summary.csv'
    with summary_path.open('w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=['role', 'count', 'PSNR_Y', 'SSIM', 'MAE', 'RMSE'])
        writer.writeheader()
        print('Mean results:', flush=True)
        for role in roles + ['secret_all']:
            rows = results[role] if role in results else [row for name in roles[1:] for row in results[name]]
            means = {key: float(np.mean([row[key] for row in rows])) for key in rows[0]}
            writer.writerow(dict(role=role, count=len(rows), **means))
            print(f'  {role}: ' + ', '.join(f'{key}={value:.6f}' for key, value in means.items()), flush=True)
    print(f'Per-image metrics: {csv_path}\nSummary: {summary_path}', flush=True)
    print(f'Images: {options.output_dir / "group_*"}', flush=True)


if __name__ == '__main__':
    main()
