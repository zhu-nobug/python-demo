"""Training entry point for point cloud retrieval model."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
import yaml

from data.dataset import AugmentationConfig, PointCloudDataset, collate_fn
from models.losses import metric_learning_loss
from models.point_transformer import RetrievalModel


def load_config(path: str | Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def create_dataloader(config: Dict[str, Any]) -> DataLoader:
    dataset_cfg = config["train"]["dataset"]
    augment_cfg = dataset_cfg.get("augmentations", {})
    augment = AugmentationConfig(**augment_cfg)
    dataset = PointCloudDataset(
        root=dataset_cfg["root"],
        num_points=dataset_cfg.get("num_points", 2048),
        augmentations=augment,
    )
    loader_cfg = config["train"]["dataloader"]
    return DataLoader(
        dataset,
        batch_size=loader_cfg.get("batch_size", 16),
        num_workers=loader_cfg.get("num_workers", 4),
        shuffle=loader_cfg.get("shuffle", True),
        collate_fn=collate_fn,
        drop_last=True,
    )


def create_model(config: Dict[str, Any]) -> torch.nn.Module:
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
    return model


def main(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    set_seed(config.get("seed", 42))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataloader = create_dataloader(config)
    model = create_model(config).to(device)

    optimizer = optim.AdamW(
        model.parameters(),
        lr=config["train"]["optimizer"].get("lr", 5e-4),
        weight_decay=config["train"]["optimizer"].get("weight_decay", 0.05),
    )

    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config["train"].get("epochs", 200))

    epochs = config["train"].get("epochs", 200)
    log_interval = config["train"].get("log_interval", 20)

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for step, batch in enumerate(dataloader, start=1):
            batch = {k: v.to(device) for k, v in batch.items()}
            embeddings = model(batch)
            loss, loss_dict = metric_learning_loss(
                embeddings,
                batch["label"],
                temperature=config["loss"].get("contrastive_temperature", 0.1),
                margin=config["loss"].get("triplet_margin", 0.2),
                alpha=config["loss"].get("alpha", 0.5),
            )

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss += loss.item()

            if step % log_interval == 0:
                print(
                    json.dumps(
                        {
                            "epoch": epoch,
                            "step": step,
                            "loss": loss.item(),
                            **{k: float(v.detach().cpu()) for k, v in loss_dict.items()},
                            "lr": optimizer.param_groups[0]["lr"],
                        }
                    )
                )
        scheduler.step()
        avg_loss = total_loss / len(dataloader)
        print(json.dumps({"epoch": epoch, "avg_loss": avg_loss}))

    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), args.output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train point cloud retrieval model")
    parser.add_argument("--config", type=str, default="configs/default.yaml", help="Path to config file")
    parser.add_argument("--output", type=str, default="artifacts/model.pt", help="Path to save model weights")
    main(parser.parse_args())
