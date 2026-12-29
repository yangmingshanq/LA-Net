import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_transform(img_size: int = 224, train: bool = True, light_aug: bool = False):
    if train:
        augs = [
            transforms.RandomResizedCrop(img_size, scale=(0.7, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(20),
        ]
        if not light_aug:
            augs.append(
                transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.02)
            )
        augs += [transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
        return transforms.Compose(augs)

    return transforms.Compose(
        [
            transforms.Resize(int(round(img_size * 256 / 224))),
            transforms.CenterCrop(img_size),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


class HAM10000Dataset(Dataset):
    def __init__(self, split_csv, split: str, data_dir, transform=None):
        df = pd.read_csv(split_csv)
        self.df = df[df["split"] == split].reset_index(drop=True)
        self.root = Path(data_dir) / "extracted"
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = Image.open(self.root / row["relpath"]).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, int(row["label"]), row["image_id"]


def build_cached_transform(img_size: int = 224, train: bool = True, light_aug: bool = False):
    from torchvision.transforms import v2 as T

    if train:
        ops = [
            T.ToImage(),
            T.ToDtype(torch_float(), scale=True),
            T.RandomResizedCrop(img_size, scale=(0.7, 1.0), antialias=True),
            T.RandomHorizontalFlip(),
            T.RandomVerticalFlip(),
            T.RandomRotation(20),
        ]
        if not light_aug:
            ops.append(T.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.02))
        ops += [T.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
        return T.Compose(ops)

    return T.Compose(
        [
            T.ToImage(),
            T.ToDtype(torch_float(), scale=True),
            T.Resize(int(round(img_size * 256 / 224)), antialias=True),
            T.CenterCrop(img_size),
            T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def torch_float():
    import torch

    return torch.float32

_CACHE = {}


def _get_cache(cache_dir):
    key = str(cache_dir)
    if key not in _CACHE:
        arr = np.load(Path(cache_dir) / "images_256.npy", mmap_mode="r")
        index = json.loads((Path(cache_dir) / "image_index.json").read_text(encoding="utf-8"))
        _CACHE[key] = (arr, index)
    return _CACHE[key]


class CachedHAM10000Dataset(Dataset):
    def __init__(self, split_csv, split: str, data_dir, transform=None):
        df = pd.read_csv(split_csv)
        self.df = df[df["split"] == split].reset_index(drop=True)
        self.cache_dir = str(Path(data_dir) / "cache")
        self.transform = transform
        self.ids = self.df["image_id"].astype(str).tolist()
        self.labels = self.df["label"].astype(int).tolist()

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        arr, index = _get_cache(self.cache_dir)
        img = np.asarray(arr[index[self.ids[idx]]])
        if self.transform is not None:
            img = self.transform(img)
        return img, self.labels[idx], self.ids[idx]
