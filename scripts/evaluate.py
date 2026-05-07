"""Run all four explainer evaluators and aggregate their results.

Spawns each evaluator as a separate subprocess (so each keeps its own
isolated argparse + seed handling), reads each one's ``summary.json`` and
consolidates everything into two CSVs:

* ``results_explainers.csv`` (one row per explainer, summary)
* ``results_explainers_detail.csv`` (one row per (explainer, perturbation))

Examples:

    python scripts/evaluate.py --n-perturbations 5
    python scripts/evaluate.py --top-k 5 --explainers gnnexplainer pgexplainer
    python scripts/evaluate.py --skip-run                 # just re-aggregate CSVs
    python scripts/evaluate.py --require-correct-prediction
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gnn_explainers.explainability.loader import resolve_device  # noqa: E402


EXPLAINERS: dict[str, dict[str, str]] = {
    "captum_ig":    {"module": "gnn_explainers.explainability.evaluators.captum",       "subdir": "captum_eval"},
    "gnnexplainer": {"module": "gnn_explainers.explainability.evaluators.gnnexplainer", "subdir": "gnnexplainer_eval"},
    "graphmask":    {"module": "gnn_explainers.explainability.evaluators.graphmask",    "subdir": "graphmask_eval"},
    "pgexplainer":  {"module": "gnn_explainers.explainability.evaluators.pgexplainer",  "subdir": "pgexplainer_eval"},
}


SUMMARY_COLS = [
    "explainer",
    "n_perturbations",
    "n_eligible",
    "skipped_incorrect_prediction",
    "require_correct_prediction",
    "top_k",
    "top_k_ratio",
    "top_k_edges_ratio",
    "hit_rate_nodes",
    "hit_rate_edges",
    "node_hit_at_k",
    "edge_hit_at_k",
    "node_matches",
    "node_evaluable",
    "edge_matches",
    "edge_evaluable",
    "seed",
    "device",
    "motif",
    "dataset_dir",
    "artifact",
]


DETAIL_COLS = [
    "explainer",
    "perturbation_name",
    "perturbed_graph_id",
    "base_graph_id",
    "target_node",
    "label_before",
    "label_after",
    "predicted_class_on_original",
    "prediction_matches_label_before",
    "removed_nodes",
    "removed_edges",
    "top_k_nodes",
    "top_k_edges",
    "topk_nodes",
    "topk_edges",
    "has_node_match",
    "has_edge_match",
    "node_hit_at_k",
    "edge_hit_at_k",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("datasets/house_cycle5_star5"),
    )
    parser.add_argument(
        "--artifact",
        type=Path,
        default=Path("results/multimotif_house_cycle5_star5/datasets_residual_gcn.pt"),
    )
    parser.add_argument("--n-perturbations", type=int, default=5)
    parser.add_argument(
        "--top-k", type=int, default=None,
        help="Fixed K for node and edge rankings. Defaults to 5.",
    )
    parser.add_argument("--top-k-ratio", type=float, default=None)
    parser.add_argument(
        "--top-k-edges-ratio", type=float, default=None,
        help="Fraction of edges to keep when --top-k is omitted. Defaults to --top-k-ratio.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Evaluation device. Use 'auto' to prefer CUDA when available.",
    )
    parser.add_argument("--motif", type=str, default=None)
    parser.add_argument("--require-correct-prediction", action="store_true")
    parser.add_argument(
        "--output-dir", type=Path, default=Path("explanations/eval_all"),
    )
    parser.add_argument(
        "--explainers", nargs="+",
        choices=list(EXPLAINERS.keys()), default=list(EXPLAINERS.keys()),
    )
    parser.add_argument("--skip-run", action="store_true")
    args = parser.parse_args()
    if args.top_k is None and args.top_k_ratio is None:
        args.top_k = 5
    return args


def run_explainer(name: str, cfg: dict[str, str], args: argparse.Namespace) -> Path:
    out_dir = args.output_dir / cfg["subdir"]
    summary_path = out_dir / "summary.json"
    if args.skip_run:
        return summary_path

    cmd = [
        sys.executable, "-m", cfg["module"],
        "--dataset-dir", str(args.dataset_dir),
        "--artifact", str(args.artifact),
        "--n-perturbations", str(args.n_perturbations),
        "--seed", str(args.seed),
        "--device", args.device,
        "--output-dir", str(out_dir),
    ]
    edge_ratio = (
        args.top_k_edges_ratio
        if args.top_k_edges_ratio is not None
        else args.top_k_ratio
    )
    if name == "pgexplainer":
        if args.top_k is not None:
            cmd += ["--top-k-edges", str(args.top_k)]
        else:
            cmd += ["--top-k-edges-ratio", str(edge_ratio)]
    elif name in {"gnnexplainer", "graphmask"}:
        if args.top_k is not None:
            cmd += ["--top-k", str(args.top_k), "--top-k-edges", str(args.top_k)]
        else:
            cmd += ["--top-k-ratio", str(args.top_k_ratio)]
            if args.top_k_edges_ratio is not None:
                cmd += ["--top-k-edges-ratio", str(args.top_k_edges_ratio)]
    else:
        if args.top_k is not None:
            cmd += ["--top-k", str(args.top_k)]
        else:
            cmd += ["--top-k-ratio", str(args.top_k_ratio)]
    if args.motif:
        cmd += ["--motif", args.motif]
    if args.require_correct_prediction:
        cmd += ["--require-correct-prediction"]

    print(f"\n=== Running {name}: {' '.join(cmd)} ===")
    subprocess.run(cmd, check=True, cwd=REPO_ROOT)
    return summary_path


def summary_row(name: str, summary: dict) -> dict:
    cfg = summary.get("config", {})
    row = {col: "" for col in SUMMARY_COLS}
    row["explainer"] = name
    row["n_perturbations"] = cfg.get("n_perturbations", "")
    row["n_eligible"] = cfg.get("n_eligible", "")
    row["seed"] = cfg.get("seed", "")
    row["device"] = cfg.get("device", "")
    row["motif"] = cfg.get("motif", "") if cfg.get("motif") is not None else ""
    row["dataset_dir"] = cfg.get("dataset_dir", "")
    row["artifact"] = cfg.get("artifact", "")
    row["require_correct_prediction"] = cfg.get(
        "require_correct_prediction", ""
    )
    row["top_k"] = cfg.get("top_k", "")
    row["top_k_ratio"] = cfg.get("top_k_ratio", "")
    row["top_k_edges_ratio"] = cfg.get("top_k_edges_ratio", "")
    if row["top_k"] == "":
        top_k_nodes = cfg.get("top_k_nodes", "")
        top_k_edges = cfg.get("top_k_edges", "")
        if top_k_nodes not in ("", None) and top_k_edges not in ("", None):
            row["top_k"] = f"nodes={top_k_nodes};edges={top_k_edges}"
        elif top_k_nodes not in ("", None):
            row["top_k"] = top_k_nodes
        elif top_k_edges not in ("", None):
            row["top_k"] = top_k_edges
    row["skipped_incorrect_prediction"] = summary.get(
        "skipped_incorrect_prediction", ""
    )

    for prefix in ("node", "edge"):
        key = f"{prefix}_hit_at_k"
        row[key] = summary.get(key, "")

    if name == "captum_ig":
        row["hit_rate_nodes"] = summary.get(
            "hit_rate_nodes", summary.get("hit_rate", "")
        )
        row["node_matches"] = summary.get("node_matches", "")
        row["node_evaluable"] = summary.get("node_evaluable", "")
    elif name == "pgexplainer":
        row["hit_rate_edges"] = summary.get("hit_rate_edges", "")
        row["edge_matches"] = summary.get("edge_matches", "")
        row["edge_evaluable"] = summary.get("edge_evaluable", "")
    else:
        row["hit_rate_nodes"] = summary.get("hit_rate_nodes", "")
        row["hit_rate_edges"] = summary.get("hit_rate_edges", "")
        row["node_matches"] = summary.get("node_matches", "")
        row["node_evaluable"] = summary.get("node_evaluable", "")
        row["edge_matches"] = summary.get("edge_matches", "")
        row["edge_evaluable"] = summary.get("edge_evaluable", "")

    return row


def _format_edges(edges) -> str:
    parts = []
    for e in edges or []:
        if isinstance(e, (list, tuple)) and len(e) == 2:
            parts.append(f"{e[0]}-{e[1]}")
    return ";".join(parts)


def _format_topk_edges(topk) -> str:
    parts = []
    for item in topk or []:
        edge = item.get("edge") if isinstance(item, dict) else None
        if isinstance(edge, (list, tuple)) and len(edge) == 2:
            parts.append(f"{edge[0]}-{edge[1]}")
    return ";".join(parts)


def detail_rows(name: str, summary: dict) -> list[dict]:
    rows = []
    for p in summary.get("perturbations", []):
        row = {col: "" for col in DETAIL_COLS}
        row["explainer"] = name
        row["perturbation_name"] = p.get("perturbation_name", "remove_nodes")
        row["perturbed_graph_id"] = p.get("perturbed_graph_id", "")
        row["base_graph_id"] = p.get("base_graph_id", "")
        row["target_node"] = p.get("target_node", "")
        row["label_before"] = p.get("label_before", "")
        row["label_after"] = p.get("label_after", "")
        row["predicted_class_on_original"] = p.get("predicted_class_on_original", "")
        row["prediction_matches_label_before"] = p.get(
            "prediction_matches_label_before", ""
        )
        row["removed_nodes"] = ";".join(str(n) for n in (p.get("removed_nodes") or []))
        row["removed_edges"] = _format_edges(p.get("removed_edges"))
        row["top_k_nodes"] = p.get("top_k_nodes", "")
        row["top_k_edges"] = p.get("top_k_edges", "")
        row["topk_nodes"] = ";".join(
            str(item["node_id"])
            for item in (p.get("topk_important_nodes") or [])
            if isinstance(item, dict) and "node_id" in item
        )
        row["topk_edges"] = _format_topk_edges(p.get("topk_important_edges"))

        if name == "captum_ig":
            row["has_node_match"] = bool(p.get("has_match", False))
            row["has_edge_match"] = ""
        elif name == "pgexplainer":
            row["has_node_match"] = ""
            row["has_edge_match"] = bool(p.get("has_edge_match", False))
        else:
            row["has_node_match"] = bool(p.get("has_node_match", False))
            row["has_edge_match"] = bool(p.get("has_edge_match", False))

        for prefix in ("node", "edge"):
            key = f"{prefix}_hit_at_k"
            row[key] = p.get(key, "")

        rows.append(row)
    return rows


def write_csv(path: Path, columns: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    print("Device:", device)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    summaries: dict[str, dict] = {}
    failed: list[str] = []

    for name, cfg in EXPLAINERS.items():
        if name not in args.explainers:
            continue
        try:
            summary_path = run_explainer(name, cfg, args)
            if not summary_path.exists():
                raise FileNotFoundError(f"{summary_path} not found")
            with summary_path.open(encoding="utf-8") as f:
                summaries[name] = json.load(f)
        except subprocess.CalledProcessError as e:
            print(f"[WARN] {name} subprocess failed (exit {e.returncode}); skipping.")
            failed.append(name)
        except Exception as e:
            print(f"[WARN] {name} failed: {e}; skipping.")
            failed.append(name)

    summary_csv = args.output_dir / "results_explainers.csv"
    detail_csv = args.output_dir / "results_explainers_detail.csv"

    summary_rows = [summary_row(n, summaries[n]) for n in summaries]
    detail = [r for n in summaries for r in detail_rows(n, summaries[n])]

    write_csv(summary_csv, SUMMARY_COLS, summary_rows)
    write_csv(detail_csv, DETAIL_COLS, detail)

    print(f"\n[done] Aggregated {len(summaries)} explainer(s) into:")
    print(f"  - {summary_csv}")
    print(f"  - {detail_csv}")
    if failed:
        print(f"[done] Failed/skipped: {failed}")


if __name__ == "__main__":
    main()
