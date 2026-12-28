"""Shared defaults and paths for training and evaluation."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Type

import torch


ROOT = Path(__file__).resolve().parent


def task_name(num_secret: int) -> str:
    return "single" if num_secret == 1 else f"multiple_{num_secret}"


@dataclass
class Args:
    # Single-image entry points always use one secret.
    num_secret: int = 4
    single_batch_size: int = 4
    multi_batch_size: int = 4  # Covers per batch, excluding secrets.
    image_size_train: int = 256
    image_size_test_single: int = 256
    image_size_test_multiple: int = 256
    model_variant: str = "RDSFormer-B"
    output_act: Optional[Type[torch.nn.Module]] = None
    norm_train: Optional[str] = "clamp"
    device: torch.device = field(default_factory=lambda: torch.device(
        "cuda:0" if torch.cuda.is_available() else "cpu"
    ))

    lr: float = 2e-4
    warmup_epochs: int = 20
    warmup_lr_init: float = 5e-6
    epochs: int = 4000
    val_freq: int = 10
    save_freq: int = 500
    latest_freq: int = 30
    resume_latest: bool = False
    resume_epoch: int = 0

    data_dir: Path = ROOT / "data"
    checkpoints_dir: Path = ROOT / "checkpoints"
    results_dir: Path = ROOT / "results"

    def checkpoint_dir(self, num_secret: int) -> Path:
        return self.checkpoints_dir / task_name(num_secret)

    def result_dir(self, num_secret: int) -> Path:
        return self.results_dir / task_name(num_secret)

    def final_path(self, num_secret: int) -> Path:
        return self.checkpoint_dir(num_secret) / f"RDSFormer_{task_name(num_secret)}.pth"

    def epoch_path(self, num_secret: int, epoch: int) -> Path:
        return self.checkpoint_dir(num_secret) / f"epoch_{epoch:05d}.pth"

    def latest_path(self, num_secret: int) -> Path:
        return self.checkpoint_dir(num_secret) / "latest.pth"

    def load_path(self, num_secret: int, *, resume: bool = False) -> Path:
        """Prefer new paths. Older experiment folders are read-only fallbacks."""
        if resume and self.resume_latest:
            path = self.latest_path(num_secret)
            legacy_name = "latest_checkpoint.pt"
        elif resume and self.resume_epoch:
            path = self.epoch_path(num_secret, self.resume_epoch)
            legacy_name = f"model_checkpoint_{self.resume_epoch:05d}.pt"
        else:
            path = self.final_path(num_secret)
            legacy_name = "yes.pt"
        legacy = self.checkpoints_dir.parent / "checkpoint" / "yes" / task_name(num_secret) / legacy_name
        return legacy if not path.exists() and legacy.is_file() else path
