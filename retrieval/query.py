"""Query the Faiss index with a given point cloud."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

import faiss
import numpy as np
import open3d as o3d
import torch
import yaml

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
    model.eval()
    return model


def load_point_cloud(path: str | Path, num_points: int) -> tuple[torch.Tensor, torch.Tensor]:
    mesh = o3d.io.read_triangle_mesh(str(path))
    if mesh.is_empty():
        raise ValueError(f"Mesh at {path} is empty")
    pcd = mesh.sample_points_uniformly(number_of_points=num_points)
    pcd.estimate_normals()
    points = torch.from_numpy(np.asarray(pcd.points)).float()
    normals = torch.from_numpy(np.asarray(pcd.normals)).float()
    return points, normals


def main(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = create_model(config, device)
    state_dict = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(state_dict)

    embeddings_data = np.load(args.embeddings_path, allow_pickle=True).item()
    embeddings = embeddings_data["embeddings"]
    labels = embeddings_data["labels"]
    files = embeddings_data["files"]

    index = faiss.read_index(args.index_path)
    index.nprobe = config["retrieval"].get("nprobe", 16)

    dataset_cfg = config["train"]["dataset"]
    query_points, query_normals = load_point_cloud(args.query_path, dataset_cfg.get("num_points", 2048))
    query_batch = {
        "points": query_points.unsqueeze(0).to(device),
        "normals": query_normals.unsqueeze(0).to(device),
    }

    with torch.no_grad():
        embedding = model(query_batch).cpu().numpy().astype("float32")

    distances, indices = index.search(embedding, config["retrieval"].get("topk", 10))
    results = []
    for dist, idx in zip(distances[0], indices[0]):
        results.append({"distance": float(dist), "label": int(labels[idx]), "path": str(files[idx])})

    print(json.dumps({"query": args.query_path, "results": results}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Query retrieval index")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--checkpoint", type=str, default="artifacts/model.pt")
    parser.add_argument("--index_path", type=str, default="artifacts/index.faiss")
    parser.add_argument("--embeddings_path", type=str, default="artifacts/embeddings.npy")
    parser.add_argument("--query_path", type=str, required=True)
    main(parser.parse_args())
