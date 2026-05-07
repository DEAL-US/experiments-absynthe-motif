"""Train one model per dataset combination and aggregate metrics into a CSV.

The list of runs is hardcoded below — edit ``RUNS`` to change which dataset
combinations get trained. Output goes to ``results/<run_name>/`` plus a
combined ``results/summary.csv``.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gnn_explainers.training import run_training  # noqa: E402


SHARED_CONFIG = dict(
    model="residual_gcn",
    hidden_dim=32,
    num_layers=5,
    dropout=0.0,
    lr=0.001,
    optimizer="adamw",
    weight_decay=1e-4,
    epochs=500,
    patience=100,
    val_ratio=0.2,
    test_ratio=0.2,
    seed=42,
    device="auto",
    perturbations=None,
)

DATASET_ROOT = Path("datasets")
RESULTS_ROOT = Path("results")

RUNS: list[tuple[str, list[str]]] = [
    ("house", ["house"]),
    ("cycle_5", ["cycle_5"]),
    ("star_5", ["star_5"]),
    # ("unimotif_house_cycle_5_star_5", ["house", "cycle_5", "star_5"]),
    ("multimotif_house_cycle5_star5", ["house_cycle5_star5"]),
]


def build_args(run_name: str, dataset_names: list[str]) -> SimpleNamespace:
    return SimpleNamespace(
        dataset_dir=DATASET_ROOT,
        dataset_names=dataset_names,
        artifact_dir=RESULTS_ROOT / run_name,
        **SHARED_CONFIG,
    )


def flatten_metrics(prefix: str, metrics: dict | None) -> dict:
    if not metrics:
        return {}
    flat: dict = {}
    for key, value in metrics.items():
        if isinstance(value, (dict, list)):
            continue
        flat[f"{prefix}_{key}"] = value
    return flat


def main() -> None:
    summary_rows: list[dict] = []
    for run_name, dataset_names in RUNS:
        print(f"\n=== Run: {run_name} | datasets={dataset_names} ===")
        args = build_args(run_name, dataset_names)
        result = run_training(args, use_mlflow=False, run_name=run_name)

        row = {
            "run_name": run_name,
            "datasets": "|".join(dataset_names),
            "best_epoch": result.get("best_epoch"),
            **flatten_metrics("val", result.get("validation")),
            **flatten_metrics("test", result.get("test")),
        }
        summary_rows.append(row)

    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
    csv_path = RESULTS_ROOT / "summary.csv"
    priority = ["run_name", "datasets", "best_epoch"]
    all_keys = {key for row in summary_rows for key in row}
    fieldnames = priority + sorted(all_keys - set(priority))

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)

    print(f"\n=== Summary saved to {csv_path} ===")
    for row in summary_rows:
        print(f"  {row['run_name']}: test_macro_auroc={row.get('test_macro_auroc')}")


if __name__ == "__main__":
    main()
