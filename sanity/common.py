"""Helpers shared by the sanity checks."""

import argparse
import contextlib
import csv
import io
import sys
import tempfile
import types
from pathlib import Path

import torch

MANIFOLDS = ["sphere", "cylinder", "cone", "torus", "swiss_roll"]

# Label thresholds passed by the authors' script/run_image.sh.
SCRIPT_THRESHOLD = {"sphere": 1.5, "cylinder": 1.5, "cone": 0.3, "torus": 2.5, "swiss_roll": 0.5}


def parse_args(doc, **extra):
    """Parse --code and --out, plus one option per keyword (its value is the default)."""
    parser = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--code", required=True, help="path to the patched authors' repository")
    parser.add_argument("--out", required=True, type=Path)
    for name, default in extra.items():
        required = default is None
        parser.add_argument(f"--{name}", type=str if required else type(default), default=default, required=required)
    args = parser.parse_args()
    sys.path.insert(0, str(Path(args.code).resolve()))
    return args


def write_csv(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def generate(kind, threshold, n_contexts, epoch=99999):
    """Draw contexts of 100 points with the authors' generator and the settings of run_image.sh.

    The epoch only seeds the generator. Returns points, Laplacian, labels, adjacency and the
    bottom-4 eigenvectors.
    """
    from data.product_manifold import get_or_generate_data_product

    settings = types.SimpleNamespace(
        min_cylinder_radius=1.8,
        max_cylinder_radius=1.8,
        min_cylinder_height=-1.0,
        max_cylinder_height=1.0,
        min_cone_angle=0.01,
        max_cone_angle=0.098175,
        correct_adj=True,
        target_ratio=None,
        prod_threshold=threshold,
    )
    silent = io.StringIO()
    with tempfile.TemporaryDirectory() as cache, contextlib.redirect_stdout(silent), contextlib.redirect_stderr(silent):
        points, laplacian, labels, adjacency, *_, eigenvectors = get_or_generate_data_product(
            manifold_list=[kind],
            epoch=epoch,
            batch_size=n_contexts,
            n_samples=100,
            scale_rbf=10.0,
            k_nn=6,
            device=torch.device("cpu"),
            label_percent=40,
            context_size=20,
            k_feat=4,
            data_dir=cache,
            force=True,
            args=settings,
        )
    return points, laplacian, labels, adjacency, eigenvectors


def build_model():
    """The authors' model in the README configuration (2-layer ICL head, RBF kernel, feed-forward)."""
    from models.joint_model_image_modified import EndToEndLapPEICLTransformer

    return EndToEndLapPEICLTransformer(raw_dim=3, icl_type=2, use_ff=True, kernel="rbf")


def unit_rows(features):
    """Scale each point's feature vector to length 1, as the training code does."""
    return features / (features.norm(dim=2, keepdim=True) + 1e-8)
