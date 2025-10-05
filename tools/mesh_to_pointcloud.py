"""Utility to convert triangle meshes into point clouds stored as .npz."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import open3d as o3d


def sample_mesh(path: Path, num_points: int) -> np.ndarray:
    mesh = o3d.io.read_triangle_mesh(str(path))
    if mesh.is_empty():
        raise ValueError(f"Mesh {path} is empty")
    pcd = mesh.sample_points_poisson_disk(number_of_points=num_points)
    return np.asarray(pcd.points, dtype=np.float32)


def main(args: argparse.Namespace) -> None:
    input_paths = sorted(Path(args.input).glob("**/*.obj"))
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    for path in input_paths:
        points = sample_mesh(path, args.num_points)
        normals = None
        if args.compute_normals:
            pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
            pcd.estimate_normals()
            normals = np.asarray(pcd.normals, dtype=np.float32)
        else:
            normals = np.zeros_like(points, dtype=np.float32)

        target = output_dir / f"{path.stem}.npz"
        np.savez_compressed(target, points=points, normals=normals, label=args.label)
        print(f"Saved {target}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Sample meshes into point clouds")
    parser.add_argument("--input", type=str, required=True, help="Directory containing mesh files (.obj)")
    parser.add_argument("--output", type=str, default="data/processed", help="Directory to save npz point clouds")
    parser.add_argument("--num_points", type=int, default=2048)
    parser.add_argument("--label", type=int, default=0)
    parser.add_argument("--compute_normals", action="store_true")
    main(parser.parse_args())
