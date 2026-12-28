"""DIV2K training data. Importing this module never scans a dataset."""

import os

import albumentations as A
import cv2
import torch
from albumentations.pytorch import ToTensorV2
from natsort import natsorted
from torch.utils.data import DataLoader, Dataset, Sampler


class DIV2KDataset(Dataset):
    def __init__(self, folder, image_size, training):
        if not folder.is_dir():
            raise FileNotFoundError(f"DIV2K directory not found: {folder}")
        self.files = natsorted(
            str(p) for p in folder.rglob("*")
            if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"}
        )
        if training:
            self.transform = A.Compose([
                A.RandomCrop(width=image_size, height=image_size),
                A.RandomRotate90(),
                A.HorizontalFlip(),
                A.ChannelShuffle(p=0.3),
                ToTensorV2(),
            ])
        else:
            self.transform = A.Compose([
                A.CenterCrop(width=image_size, height=image_size),
                ToTensorV2(),
            ])

    def __getitem__(self, index):
        path = self.files[index]
        image = cv2.imread(path)
        if image is None:
            raise ValueError(f"Cannot read image: {path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return self.transform(image=image)["image"] / 255.0

    def __len__(self):
        return len(self.files)


class PairedDIV2KDataset(DIV2KDataset):
    def __getitem__(self, indices):
        cover, secret = indices
        return super().__getitem__(cover), super().__getitem__(secret)


class CoverSecretPairSampler(Sampler):
    def __init__(self, dataset, shuffle_secret):
        self.size = len(dataset)
        self.shuffle_secret = shuffle_secret

    def __iter__(self):
        covers = torch.randperm(self.size).tolist()
        secrets = torch.randperm(self.size).tolist() if self.shuffle_secret else range(self.size)
        return iter(zip(covers, secrets))

    def __len__(self):
        return self.size


def build_loader(args, *, num_secret, training):
    """Build only the requested split. Multi-image batches stay flat until unpacking."""
    if num_secret < 1:
        raise ValueError("num_secret must be positive")
    single = num_secret == 1
    batch_size = args.single_batch_size if single else args.multi_batch_size * (num_secret + 1)
    if batch_size < 1:
        raise ValueError("Batch size must be positive")
    split = "DIV2K_train_HR" if training else "DIV2K_valid_HR"
    folder = args.data_dir / "DIV2K" / split
    dataset_type = PairedDIV2KDataset if single else DIV2KDataset
    dataset = dataset_type(folder, args.image_size_train, training)
    if len(dataset) < batch_size:
        raise ValueError(f"Need at least {batch_size} images in {folder}, found {len(dataset)}")
    sampler = CoverSecretPairSampler(dataset, shuffle_secret=training) if single else None
    return DataLoader(
        dataset, batch_size=batch_size, sampler=sampler, shuffle=not single,
        num_workers=2 if single and training and os.name != "nt" else 0,
        pin_memory=True, drop_last=True,
    )
