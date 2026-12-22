"""PyTorch Datasets for NIH ChestX-ray14 and CheXpert (images are loaded lazily)."""

from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from daignostic.labels import FINDINGS, nih_labels_to_vector

IMAGE_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def index_images(root):
    """Map image filename -> full path for every PNG under root."""
    return {p.name: p for p in Path(root).rglob("*.png")}


def get_transform(image_size=IMAGE_SIZE, augment=False):
    """augment=True is for TRAINING only. No left-right flip: the heart belongs on one side."""
    random_changes = [
        transforms.RandomAffine(degrees=7, translate=(0.05, 0.05), scale=(0.95, 1.1),
                                interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.ColorJitter(brightness=0.15, contrast=0.15),
    ] if augment else []
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        *random_changes,
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


class ChestXrayDataset(Dataset):
    """NIH images: labels come from the "Finding Labels" text column."""

    def __init__(self, df, image_paths, transform=None):
        names = df["Image Index"].tolist()
        # Fails here, immediately, if any image is missing (not hours into training)
        self.paths = [image_paths[name] for name in names]
        self.labels = self.read_labels(df)
        self.transform = transform

    def read_labels(self, df):
        return torch.tensor([nih_labels_to_vector(s) for s in df["Finding Labels"]],
                            dtype=torch.float32)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as img:
            image = img.convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, self.labels[index]


class CheXpertDataset(ChestXrayDataset):
    """Prepared CheXpert images: labels are already one column per finding (1, 0 or -1)."""

    def read_labels(self, df):
        labels = torch.tensor(df[FINDINGS].to_numpy(), dtype=torch.float32)
        if not torch.isin(labels, torch.tensor([-1.0, 0.0, 1.0])).all():
            raise ValueError("CheXpert labels must be 1, 0 or -1")
        return labels
