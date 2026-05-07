"""CLI entry point for training a GNN or running an MLflow sweep.

Run from the repository root, for example:

    python scripts/train.py --model residual_gcn --num-layers 6
    python scripts/train.py --mode sweep --sweep-models gcn residual_gcn
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gnn_explainers.model import AVAILABLE_MODELS  # noqa: E402
from gnn_explainers.training import run_sweep, run_training  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train a GNN for node classification on GraphML datasets, or "
            "launch an MLflow-backed hyperparameter sweep. Each node uses "
            "the constant feature x = 1.0 and the GraphML 'label' attribute "
            "as the target class."
        )
    )
    parser.add_argument("--model", type=str, default="residual_gcn", choices=AVAILABLE_MODELS)
    parser.add_argument(
        "--mode", type=str, default="train", choices=["train", "sweep"],
        help="Single training run or MLflow sweep.",
    )
    parser.add_argument("--dataset-dir", type=Path, default=Path("datasets"))
    parser.add_argument(
        "--perturbations",
        type=str,
        nargs="+",
        default=None,
        help=(
            "Subset of subfolders to load per motif (e.g. originals, "
            "edge_perturbation, remove_nodes). If omitted every subfolder "
            "with GraphML files is used."
        ),
    )
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--hidden-dim", type=int, default=32)
    parser.add_argument(
        "--num-layers", type=int, default=5,
        help="Use at least 4 layers for residual_gcn.",
    )
    parser.add_argument("--dropout", type=float, default=0)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument(
        "--optimizer", type=str, default="adamw", choices=["adam", "adamw", "sgd"],
    )
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--test-ratio", type=float, default=0.2)
    parser.add_argument("--patience", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Training device. Use 'auto' to prefer CUDA when available.",
    )
    parser.add_argument("--artifact-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--use-mlflow", action="store_true")
    parser.add_argument("--mlflow-experiment", type=str, default=None)
    parser.add_argument("--mlflow-tracking-uri", type=str, default=None)
    parser.add_argument("--mlflow-run-name", type=str, default=None)
    parser.add_argument("--sweep-hidden-dims", type=int, nargs="+", default=[16, 32, 64])
    parser.add_argument(
        "--sweep-models", type=str, nargs="+",
        default=["gcn", "residual_gcn"], choices=AVAILABLE_MODELS,
    )
    parser.add_argument("--sweep-num-layers", type=int, nargs="+", default=[2, 3, 4, 5])
    parser.add_argument("--sweep-dropouts", type=float, nargs="+", default=[0, 0.2, 0.4])
    parser.add_argument("--sweep-lrs", type=float, nargs="+", default=[0.01, 0.001])
    parser.add_argument(
        "--sweep-optimizers", type=str, nargs="+",
        default=["adam", "adamw", "sgd"], choices=["adam", "adamw", "sgd"],
    )
    parser.add_argument("--sweep-weight-decays", type=float, nargs="+", default=[1e-4])
    parser.add_argument("--sweep-seeds", type=int, nargs="+", default=[42])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "sweep":
        run_sweep(args)
        return
    run_training(args, use_mlflow=args.use_mlflow, run_name=args.mlflow_run_name)


if __name__ == "__main__":
    main()
