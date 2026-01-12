from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple, Dict

import numpy as np
import pandas as pd
from PIL import Image

import torch
from torch.utils.data import Dataset
from torchvision import transforms


TARGETS = ["Dry_Green_g", "Dry_Dead_g", "Dry_Clover_g", "GDM_g", "Dry_Total_g"]
T2I = {t: i for i, t in enumerate(TARGETS)}


@dataclass
class DatasetConfig:
    data_dir: Path
    img_size: int = 224


def build_transforms(img_size: int, train: bool) -> transforms.Compose:
    if train:
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
            transforms.ToTensor(),
        ])
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
    ])


def target_onehot(name: str) -> np.ndarray:
    v = np.zeros(len(TARGETS), dtype=np.float32)
    v[T2I[name]] = 1.0
    return v


class BiomassTrainDataset(Dataset):
    def __init__(self, csv_path: Path, cfg: DatasetConfig, train: bool = True):
        self.cfg = cfg
        self.df = pd.read_csv(csv_path)

        # Expect columns: image_path, target_name, target
        # image_path can be like "train/IDxxxx.jpg" OR just "IDxxxx.jpg"
        self.transforms = build_transforms(cfg.img_size, train=train)

    def __len__(self) -> int:
        return len(self.df)

    def _resolve_image(self, rel: str) -> Path:
        p = Path(rel)
        if p.is_absolute():
            return p
        # If csv says "train/xxx.jpg", join with data_dir
        # If csv says just "xxx.jpg", assume data_dir/train/xxx.jpg
        full = self.cfg.data_dir / p
        if full.exists():
            return full
        full2 = self.cfg.data_dir / "train" / p
        return full2

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        img_path = self._resolve_image(str(row["image_path"]))
        target_name = str(row["target_name"])
        y = float(row["target"])

        img = Image.open(img_path).convert("RGB")
        x_img = self.transforms(img)

        # feature vector: 5-dim target one-hot (you can add more later)
        x_feat = torch.from_numpy(target_onehot(target_name))

        return x_img, x_feat, torch.tensor(y, dtype=torch.float32)


class BiomassTestDataset(Dataset):
    """
    Reads test.csv (long format) and returns (image, features, sample_id).
    """
    def __init__(self, csv_path: Path, cfg: DatasetConfig):
        self.cfg = cfg
        self.df = pd.read_csv(csv_path)
        self.transforms = build_transforms(cfg.img_size, train=False)

    def __len__(self) -> int:
        return len(self.df)

    def _resolve_image(self, rel: str) -> Path:
        p = Path(rel)
        if p.is_absolute():
            return p
        full = self.cfg.data_dir / p
        if full.exists():
            return full
        full2 = self.cfg.data_dir / "test" / p
        return full2

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        sample_id = str(row["sample_id"])
        img_path = self._resolve_image(str(row["image_path"]))
        target_name = str(row["target_name"])

        img = Image.open(img_path).convert("RGB")
        x_img = self.transforms(img)
        x_feat = torch.from_numpy(target_onehot(target_name))

        return x_img, x_feat, sample_id
