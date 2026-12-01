"""Training building blocks extracted from main.ipynb so retrain.py can run them unattended.

Transforms, the epoch loop and hyperparameter defaults match the notebook. Data
splits are derived from a hash of each file name instead of a random shuffle so
they are identical on every run: the reference set used to judge a new model is
never accidentally trained on by a later fine-tune.
"""

import hashlib
import logging
import math
from dataclasses import dataclass
from pathlib import Path

import timm
import torch
import torchvision.transforms.v2 as transforms
from cjm_torchvision_tfms.core import PadSquare, ResizeMax

# cjm_pytorch_utils (imported by cjm_torchvision_tfms) calls logging.disable(WARNING) at
# import time, which would silence every INFO log in retrain.py; undo that global side effect.
logging.disable(logging.NOTSET)
from PIL import Image, ImageOps
from torch.amp import autocast
from torch.utils.data import DataLoader, Dataset

logger = logging.getLogger("gesture_train")

TRAIN_SIZE = 288
FILL = (0, 0, 0)
IMG_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


@dataclass(frozen=True)
class Sample:
    path: Path
    label: str


class SampleDataset(Dataset):
    """Images with explicit labels (feedback images aren't in per-class folders)."""

    # Stores samples, the class-to-index map and transforms.
    def __init__(self, samples: list[Sample], class_to_idx: dict[str, int], tfms):
        self.samples, self.class_to_idx, self.tfms = samples, class_to_idx, tfms

    # Returns the number of samples.
    def __len__(self):
        return len(self.samples)

    # Loads one image upright as RGB, applies transforms and returns it with its class index.
    def __getitem__(self, i):
        s = self.samples[i]
        # Feedback photos were labeled upright in the browser, so train on them upright (HaGRID has no EXIF tags).
        img = ImageOps.exif_transpose(Image.open(s.path))
        return self.tfms(img.convert("RGB")), self.class_to_idx[s.label]


# Returns the notebook's (train, valid) transforms for the given normalization stats.
def build_transforms(mean: tuple, std: tuple, size: int = TRAIN_SIZE):
    resize_pad = transforms.Compose([ResizeMax(max_sz=size), PadSquare(shift=True, fill=FILL),
                                     transforms.Resize([size] * 2, antialias=True)])
    final = transforms.Compose([transforms.ToImage(), transforms.ToDtype(torch.float32, scale=True),
                                transforms.Normalize(mean, std)])
    train = transforms.Compose([transforms.TrivialAugmentWide(fill=FILL), resize_pad, final])
    return train, transforms.Compose([resize_pad, final])


# Maps a string to a stable bucket in [0, 100) so splits are the same on every run and machine.
def stable_bucket(key: str) -> int:
    return int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) % 100


# Lists every HaGRID image as a Sample, labeled by its folder name.
def hagrid_samples(dataset_dir: Path) -> list[Sample]:
    return sorted((Sample(p, p.parent.name) for p in Path(dataset_dir).glob("*/*") if p.suffix.lower() in IMG_SUFFIXES),
                  key=lambda s: str(s.path))


# Splits HaGRID into a fixed reference set (per_class images per class, from a reserved 10% bucket) and the replay pool.
def split_hagrid(samples: list[Sample], per_class: int) -> tuple[list[Sample], list[Sample]]:
    reference, replay, taken = [], [], {}
    for s in sorted(samples, key=lambda s: (stable_bucket(s.path.name), str(s.path))):
        if stable_bucket(s.path.name) < 10:
            if taken.get(s.label, 0) < per_class:
                reference.append(s)
                taken[s.label] = taken.get(s.label, 0) + 1
            # Reserved-bucket images beyond the quota are left out of replay too, keeping the bucket untouched.
        else:
            replay.append(s)
    return reference, replay


# Returns the best available torch device: CUDA, then Apple MPS, then CPU.
def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# Builds a timm model with num_classes outputs and loads weights from a checkpoint.
def load_checkpoint(architecture: str, num_classes: int, checkpoint: Path) -> torch.nn.Module:
    model = timm.create_model(architecture, num_classes=num_classes)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu"))
    return model


# Runs one training epoch (the notebook's run_epoch, minus the scaler path, which is CUDA-only) and returns the mean loss.
def train_epoch(model, loader, optimizer, scheduler, device) -> float:
    model.train()
    total = 0.0
    for batch_id, (inputs, targets) in enumerate(loader):
        inputs, targets = inputs.to(device), targets.to(device)
        with autocast(device.type, enabled=device.type != "cpu"):
            loss = torch.nn.functional.cross_entropy(model(inputs), targets)
        loss.backward()
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()
        if not math.isfinite(loss.item()):
            raise RuntimeError(f"Loss is {loss.item()} at batch {batch_id}; stopping")
        total += loss.item()
    return total / (batch_id + 1)


# Fine-tunes model in place on samples and returns the per-epoch training losses.
def fine_tune(model: torch.nn.Module, samples: list[Sample], class_names: list[str], mean: tuple, std: tuple,
              epochs: int = 2, lr: float = 1e-4, batch_size: int = 32, num_workers: int = 2,
              device: torch.device | None = None, seed: int = 0) -> list[float]:
    torch.manual_seed(seed)
    device = device or pick_device()
    train_tfms, _ = build_transforms(mean, std)
    dataset = SampleDataset(samples, {c: i for i, c in enumerate(class_names)}, train_tfms)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers,
                        persistent_workers=num_workers > 0, generator=torch.Generator().manual_seed(seed))
    model.to(device)
    # Lower LR than the notebook's 1e-3: we're nudging a converged model, not training from ImageNet weights.
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, eps=1e-5)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=lr, total_steps=epochs * len(loader))
    losses = []
    for epoch in range(epochs):
        losses.append(train_epoch(model, loader, optimizer, scheduler, device))
        logger.info("Fine-tune epoch %d/%d loss %.4f on %d samples", epoch + 1, epochs, losses[-1], len(samples))
    model.cpu()
    if device.type != "cpu":
        getattr(torch, device.type).empty_cache()
    return losses
