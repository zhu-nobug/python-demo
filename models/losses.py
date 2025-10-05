"""Loss functions for point cloud retrieval."""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn.functional as F


def info_nce_loss(embeddings: torch.Tensor, labels: torch.Tensor, temperature: float = 0.1) -> torch.Tensor:
    """Compute the InfoNCE loss with in-batch negatives."""
    embeddings = F.normalize(embeddings, p=2, dim=-1)
    logits = embeddings @ embeddings.t() / temperature
    labels = labels.view(-1)
    mask = torch.eq(labels.unsqueeze(1), labels.unsqueeze(0)).float()
    mask.fill_diagonal_(0)
    inf_diag = torch.full((embeddings.size(0),), float("inf"), device=embeddings.device, dtype=logits.dtype)
    logits = logits - torch.diag(inf_diag)
    eye = torch.eye(embeddings.size(0), device=embeddings.device, dtype=logits.dtype)
    exp_logits = torch.exp(logits) * (1 - eye)
    log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True) + 1e-8)
    positives = mask * log_prob
    loss = -positives.sum() / (mask.sum() + 1e-8)
    return loss


def triplet_loss(embeddings: torch.Tensor, labels: torch.Tensor, margin: float = 0.2) -> torch.Tensor:
    """Batch-hard triplet loss."""
    embeddings = F.normalize(embeddings, p=2, dim=-1)
    distance = 1 - embeddings @ embeddings.t()
    labels = labels.view(-1)

    positive_mask = torch.eq(labels.unsqueeze(1), labels.unsqueeze(0))
    positive_mask.fill_diagonal_(False)

    hardest_positive = (distance * positive_mask.float()).max(dim=1)[0]
    masked_neg = distance + (positive_mask.float() * 1e6)
    hardest_negative = masked_neg.min(dim=1)[0]

    loss = F.relu(hardest_positive - hardest_negative + margin)
    return loss.mean()


def metric_learning_loss(
    embeddings: torch.Tensor,
    labels: torch.Tensor,
    temperature: float = 0.1,
    margin: float = 0.2,
    alpha: float = 0.5,
) -> Tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Combine InfoNCE and triplet losses."""
    contrastive = info_nce_loss(embeddings, labels, temperature)
    triplet = triplet_loss(embeddings, labels, margin)
    total = alpha * contrastive + (1 - alpha) * triplet
    return total, {"loss_contrastive": contrastive, "loss_triplet": triplet}


__all__ = ["info_nce_loss", "triplet_loss", "metric_learning_loss"]
