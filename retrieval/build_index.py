"""Build Faiss index from precomputed or freshly generated embeddings."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict

import faiss
import numpy as np
import torch
from torch.utils.data import DataLoader
import yaml

from data.dataset import AugmentationConfig, PointCloudDataset, collate_fn
from models.point_transformer import RetrievalModel


def load_config(path: str | Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def create_model(config: Dict[str, Any], device: torch.device) -> torch.nn.Module:
    model_cfg = config["model"]
    model = RetrievalModel(
        input_dim=model_cfg.get("input_dim", 6),
        embed_dim=model_cfg.get("embed_dim", 256),
        depth=model_cfg.get("depth", 6),
        num_heads=model_cfg.get("num_heads", 8),
        mlp_ratio=model_cfg.get("mlp_ratio", 4.0),
        dropout=model_cfg.get("dropout", 0.0),
        projection_dim=model_cfg.get("projection_dim", model_cfg.get("embed_dim", 256)),
    )
    model.to(device)
    return model


def main(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = create_model(config, device)
    if args.checkpoint:
        state_dict = torch.load(args.checkpoint, map_location=device)
        model.load_state_dict(state_dict)
    model.eval()

    dataset_cfg = config["train"]["dataset"]
    dataset = PointCloudDataset(
        root=dataset_cfg["root"],
        num_points=dataset_cfg.get("num_points", 2048),
        augmentations=AugmentationConfig(rotation=False, jitter=False, scale=False, dropout=0.0),
    )

    loader = DataLoader(dataset, batch_size=64, collate_fn=collate_fn, shuffle=False)
    embeddings = []
    labels = []

    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            emb = model(batch)
            embeddings.append(emb.cpu().numpy())
            labels.append(batch["label"].cpu().numpy())

    embeddings = np.concatenate(embeddings, axis=0).astype("float32")
    labels = np.concatenate(labels, axis=0)

    Path(args.embeddings_path).parent.mkdir(parents=True, exist_ok=True)
    file_paths = np.array([str(f) for f in dataset.files])
    np.save(args.embeddings_path, {"embeddings": embeddings, "labels": labels, "files": file_paths})

    d = embeddings.shape[1]
    index_cfg = config["retrieval"]["faiss"]
    quantizer = faiss.IndexFlatL2(d)
    index = faiss.IndexIVFPQ(quantizer, d, index_cfg.get("nlist", 512), index_cfg.get("m", 64), 8)
    index.train(embeddings)
    index.add(embeddings)
    faiss.write_index(index, args.index_path)
    print(f"Index built with {embeddings.shape[0]} vectors → {args.index_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build retrieval index")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--checkpoint", type=str, default="artifacts/model.pt")
    parser.add_argument("--index_path", type=str, default="artifacts/index.faiss")
    parser.add_argument("--embeddings_path", type=str, default="artifacts/embeddings.npy")
    main(parser.parse_args())
