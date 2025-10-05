"""Dataset and augmentation utilities for point cloud retrieval training."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass
class AugmentationConfig:
    rotation: bool = True
    jitter: bool = True
    scale: bool = True
    dropout: float = 0.1


def random_rotation(points: torch.Tensor) -> torch.Tensor:
    """Apply a random 3D rotation sampled uniformly from SO(3)."""
    angles = torch.rand(3) * 2 * torch.pi
    Rx = torch.tensor(
        [[1, 0, 0], [0, torch.cos(angles[0]), -torch.sin(angles[0])], [0, torch.sin(angles[0]), torch.cos(angles[0])]]
    )
    Ry = torch.tensor(
        [[torch.cos(angles[1]), 0, torch.sin(angles[1])], [0, 1, 0], [-torch.sin(angles[1]), 0, torch.cos(angles[1])]]
    )
    Rz = torch.tensor(
        [[torch.cos(angles[2]), -torch.sin(angles[2]), 0], [torch.sin(angles[2]), torch.cos(angles[2]), 0], [0, 0, 1]]
    )
    rotation = Rz @ Ry @ Rx
    return points @ rotation.T


def random_scale(points: torch.Tensor, min_scale: float = 0.8, max_scale: float = 1.2) -> torch.Tensor:
    scale = torch.empty(1).uniform_(min_scale, max_scale)
    return points * scale


def random_jitter(points: torch.Tensor, std: float = 0.01, clip: float = 0.05) -> torch.Tensor:
    jitter = torch.clamp(torch.randn_like(points) * std, -clip, clip)
    return points + jitter


def random_dropout(points: torch.Tensor, normals: torch.Tensor, max_dropout_ratio: float) -> tuple[torch.Tensor, torch.Tensor]:
    if max_dropout_ratio <= 0:
        return points, normals
    dropout_ratio = torch.rand(1).item() * max_dropout_ratio
    keep_mask = torch.rand(points.size(0)) > dropout_ratio
    if keep_mask.sum() == 0:
        keep_mask[torch.randint(points.size(0), (1,))] = True
    points_kept = points[keep_mask]
    normals_kept = normals[keep_mask]
    missing = points.size(0) - points_kept.size(0)
    if missing > 0:
        replicate_idx = torch.randint(points_kept.size(0), (missing,))
        points_kept = torch.cat([points_kept, points_kept[replicate_idx]], dim=0)
        normals_kept = torch.cat([normals_kept, normals_kept[replicate_idx]], dim=0)
    perm = torch.randperm(points_kept.size(0))
    return points_kept[perm], normals_kept[perm]


class PointCloudDataset(Dataset):
    """Dataset reading preprocessed point clouds saved as numpy arrays."""

    def __init__(
        self,
        root: str | Path,
        num_points: int = 2048,
        augmentations: Optional[AugmentationConfig] = None,
        transform: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    ) -> None:
        self.root = Path(root)
        self.files = sorted(self.root.glob("*.npz"))
        if not self.files:
            raise FileNotFoundError(f"No .npz files found under {self.root}")
        self.num_points = num_points
        self.transform = transform
        self.augmentations = augmentations or AugmentationConfig()

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        file_path = self.files[index]
        data = np.load(file_path)
        points = torch.from_numpy(data["points"]).float()
        normals = torch.from_numpy(data.get("normals", np.zeros_like(data["points"])) ).float()
        label = torch.tensor(int(data.get("label", -1)))

        if points.size(0) > self.num_points:
            choice = torch.randperm(points.size(0))[: self.num_points]
            points = points[choice]
            normals = normals[choice]
        elif points.size(0) < self.num_points:
            pad_indices = torch.randint(points.size(0), (self.num_points - points.size(0),))
            points = torch.cat([points, points[pad_indices]], dim=0)
            normals = torch.cat([normals, normals[pad_indices]], dim=0)

        if self.augmentations.rotation:
            points = random_rotation(points)
            normals = random_rotation(normals)
        if self.augmentations.scale:
            points = random_scale(points)
        if self.augmentations.jitter:
            points = random_jitter(points)
        if self.augmentations.dropout > 0:
            points, normals = random_dropout(points, normals, self.augmentations.dropout)

        if self.transform is not None:
            points = self.transform(points)

        sample = {"points": points, "normals": normals, "label": label}
        return sample


def collate_fn(batch: Tuple[Dict[str, torch.Tensor], ...]) -> Dict[str, torch.Tensor]:
    """Collate function converting a list of samples to batched tensors."""
    points = torch.stack([item["points"] for item in batch], dim=0)
    normals = torch.stack([item["normals"] for item in batch], dim=0)
    labels = torch.stack([item["label"] for item in batch], dim=0)
    return {"points": points, "normals": normals, "label": labels}


__all__ = ["PointCloudDataset", "AugmentationConfig", "collate_fn"]
