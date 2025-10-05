"""Point Transformer style encoder for point cloud similarity learning."""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class MLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class PositionalEncoding(nn.Module):
    """Learnable positional encoding with relative offsets."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.linear = nn.Sequential(
            nn.Linear(3, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )

    def forward(self, relative_pos: torch.Tensor) -> torch.Tensor:
        return self.linear(relative_pos)


class PointTransformerLayer(nn.Module):
    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0, dropout: float = 0.0) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError("Embedding dimension must be divisible by number of heads")
        self.num_heads = num_heads
        self.dim = dim
        self.head_dim = dim // num_heads

        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.pos_encoding = PositionalEncoding(self.head_dim)
        self.attention_out = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = MLP(dim, int(dim * mlp_ratio), dim, dropout)

    def forward(self, x: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        residual = x
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        relative_pos = coords.unsqueeze(2) - coords.unsqueeze(1)
        pos_enc = self.pos_encoding(relative_pos)

        scores = (q.unsqueeze(3) * (k.unsqueeze(2) + pos_enc)).sum(-1) / math.sqrt(self.head_dim)
        attn = torch.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        value = v.unsqueeze(3) + pos_enc
        out = (attn.unsqueeze(-1) * value).sum(-2)
        out = out.reshape(B, N, C)
        out = self.attention_out(out)
        x = residual + self.dropout(out)
        x = self.norm1(x)
        x = x + self.dropout(self.mlp(x))
        x = self.norm2(x)
        return x


class PointTransformerEncoder(nn.Module):
    def __init__(
        self,
        input_dim: int = 6,
        embed_dim: int = 256,
        depth: int = 6,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.input_proj = nn.Linear(input_dim, embed_dim)
        self.blocks = nn.ModuleList(
            [PointTransformerLayer(embed_dim, num_heads, mlp_ratio, dropout) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, points: torch.Tensor, normals: Optional[torch.Tensor] = None) -> torch.Tensor:
        if normals is None:
            features = points
            if features.size(-1) < self.input_dim:
                pad = torch.zeros(*features.shape[:-1], self.input_dim - features.size(-1), device=features.device, dtype=features.dtype)
                features = torch.cat([features, pad], dim=-1)
        else:
            features = torch.cat([points, normals], dim=-1)
        if features.size(-1) != self.input_dim:
            raise ValueError(f"Expected feature dimension {self.input_dim}, got {features.size(-1)}")
        x = self.input_proj(features)
        coords = points
        for block in self.blocks:
            x = block(x, coords)
        x = self.norm(x)
        return x.mean(dim=1)


class ProjectionHead(nn.Module):
    def __init__(self, embed_dim: int, projection_dim: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, projection_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(x), p=2, dim=-1)


class RetrievalModel(nn.Module):
    def __init__(
        self,
        input_dim: int = 6,
        embed_dim: int = 256,
        depth: int = 6,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        projection_dim: int = 256,
    ) -> None:
        super().__init__()
        self.encoder = PointTransformerEncoder(
            input_dim=input_dim,
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            dropout=dropout,
        )
        self.head = ProjectionHead(embed_dim, projection_dim)

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        points = batch["points"]
        normals = batch.get("normals")
        features = self.encoder(points, normals)
        return self.head(features)


__all__ = ["PointTransformerEncoder", "ProjectionHead", "RetrievalModel"]
