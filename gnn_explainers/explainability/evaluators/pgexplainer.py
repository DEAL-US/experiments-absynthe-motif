"""Evaluate PGExplainer by walking from perturbations to edges.

PGExplainer is a *parameterized* explainer: it must be trained on a corpus
of (graph, node_idx) pairs before producing explanations. It only emits an
``edge_mask`` (no node mask), so only removed edges are evaluated. Removed
nodes are still drawn on the figure for context.

Pipeline:

1. Filter perturbations with class-changing targets and at least one
   removed edge.
2. Train PGExplainer once on a sample of unique original graphs.
3. For each eligible perturbation, run the trained explainer and compare
   the top-K most-important edges against the removed edges.

Outputs a JSON summary plus one PNG per perturbation.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch
from torch_geometric.data import Data
from torch_geometric.explain import Explainer, ModelConfig, PGExplainer

from gnn_explainers.explainability.common import (
    count_undirected_nonloop_edges,
    filter_correct_targets,
    prediction_matches_label,
    prefixed_metrics,
    ranking_metrics,
    resolve_top_k,
    summarize_prefixed_metrics,
)
from gnn_explainers.explainability.loader import (
    SUPPORTED_PERTURBATIONS,
    collect_eligible_perturbations,
    graph_sample_to_pyg_data,
    graphml_to_sample,
    load_artifact,
    resolve_device,
    topk_undirected_edges,
)
from gnn_explainers.explainability.viz import visualize_edge_explanation
from gnn_explainers.utils import normalize_path, set_seed


MODEL_CONFIG = ModelConfig(
    mode="multiclass_classification",
    task_level="node",
    return_type="raw",
)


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
    parser.add_argument("--top-k-edges", type=int, default=None, help="Defaults to 5.")
    parser.add_argument(
        "--top-k-edges-ratio",
        type=float,
        default=None,
        help=(
            "Fraction of undirected non-self-loop edges to keep when "
            "--top-k-edges is not provided."
        ),
    )
    parser.add_argument(
        "--pg-epochs",
        type=int,
        default=30,
        help="Number of training epochs for PGExplainer's MLP.",
    )
    parser.add_argument(
        "--pg-lr",
        type=float,
        default=0.003,
        help="Learning rate for PGExplainer's MLP.",
    )
    parser.add_argument(
        "--pg-train-graphs",
        type=int,
        default=10,
        help="Maximum number of unique original graphs to use for training.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Evaluation device. Use 'auto' to prefer CUDA when available.",
    )
    parser.add_argument("--require-correct-prediction", action="store_true")
    parser.add_argument("--motif", type=str, default=None)
    parser.add_argument(
        "--perturbation-types",
        type=str,
        nargs="+",
        choices=SUPPORTED_PERTURBATIONS,
        default=list(SUPPORTED_PERTURBATIONS),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("explanations/pgexplainer_eval"),
    )
    args = parser.parse_args()
    if args.top_k_edges is None and args.top_k_edges_ratio is None:
        args.top_k_edges = 5
    return args


def build_explainer(model, epochs: int, lr: float, device: torch.device) -> Explainer:
    explainer = Explainer(
        model=model,
        algorithm=PGExplainer(epochs=epochs, lr=lr),
        explanation_type="phenomenon",
        edge_mask_type="object",
        model_config=MODEL_CONFIG,
    )
    explainer.algorithm.to(device)
    return explainer


def train_pgexplainer(
    explainer: Explainer,
    train_data_list: list[Data],
    epochs: int,
) -> None:
    for epoch in range(epochs):
        for train_data in train_data_list:
            for node_idx in range(train_data.num_nodes):
                explainer.algorithm.train(
                    epoch,
                    explainer.model,
                    train_data.x,
                    train_data.edge_index,
                    target=train_data.y,
                    index=node_idx,
                    edge_weight=train_data.edge_weight,
                )


def run_pgexplainer(explainer: Explainer, data: Data, target_node: int) -> torch.Tensor:
    explanation = explainer(
        data.x,
        data.edge_index,
        index=target_node,
        target=data.y,
        edge_weight=data.edge_weight,
    )
    return explanation.edge_mask.detach().cpu()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    rng = random.Random(args.seed)
    device = resolve_device(args.device)

    print(f"[1/5] Loading artifact: {args.artifact}")
    print(f"      Device: {device}")
    model, config, label_to_id = load_artifact(args.artifact, device=device)
    id_to_label = {v: k for k, v in label_to_id.items()}

    metadata_path = args.dataset_dir / "metadata.json"
    with metadata_path.open(encoding="utf-8") as f:
        metadata = json.load(f)

    eligible = collect_eligible_perturbations(
        metadata,
        motif=args.motif,
        perturbation_types=args.perturbation_types,
        require_edges=True,
    )
    if not eligible:
        raise SystemExit(
            "No perturbations with class changes and removed edges"
            + (f" and motif='{args.motif}'" if args.motif else "")
            + f" found among types {args.perturbation_types}."
        )

    print(f"[2/5] Training PGExplainer (epochs={args.pg_epochs}, lr={args.pg_lr})")
    unique_paths: list[Path] = []
    seen_paths: set[str] = set()
    for item in eligible:
        p = normalize_path(item["entry"]["original_graph_path"])
        key = str(p)
        if key in seen_paths:
            continue
        seen_paths.add(key)
        unique_paths.append(p)
    rng.shuffle(unique_paths)
    train_paths = unique_paths[: args.pg_train_graphs]
    train_data_list: list[Data] = []
    for p in train_paths:
        sample, _ = graphml_to_sample(p, label_to_id)
        train_data_list.append(graph_sample_to_pyg_data(sample, device=device))
    print(f"      Training on {len(train_data_list)} unique original graphs")
    explainer = build_explainer(model, epochs=args.pg_epochs, lr=args.pg_lr, device=device)
    train_pgexplainer(explainer, train_data_list, args.pg_epochs)

    print(
        f"[3/5] Evaluating up to {args.n_perturbations}/{len(eligible)} "
        "eligible perturbations"
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict] = []
    edge_matches = 0
    edge_evaluable = 0
    type_counts: dict[str, int] = {}
    skipped_incorrect_prediction = 0

    candidates = list(eligible)
    rng.shuffle(candidates)

    for item in candidates:
        if len(results) >= args.n_perturbations:
            break
        entry = item["entry"]
        targets = item["targets"]
        removed_nodes = item["removed_nodes"]
        removed_edges = item["removed_edges"]
        perturbation_name = entry["perturbation_name"]
        base_graph_id = entry["base_graph_id"]
        original_path = normalize_path(entry["original_graph_path"])

        sample, _ = graphml_to_sample(original_path, label_to_id)
        data = graph_sample_to_pyg_data(sample, device=device)
        with torch.no_grad():
            logits = model(data.x, data.edge_index, edge_weight=data.edge_weight)
            predictions = logits.argmax(dim=1).detach().cpu().tolist()

        if args.require_correct_prediction:
            valid_targets = filter_correct_targets(targets, predictions, label_to_id)
            if not valid_targets:
                skipped_incorrect_prediction += 1
                continue
        else:
            valid_targets = targets

        target_node, before_label, after_label = rng.choice(valid_targets)
        pred_class_orig = int(predictions[target_node])
        prediction_matches = prediction_matches_label(
            pred_class_orig, before_label, label_to_id,
        )
        type_counts[perturbation_name] = type_counts.get(perturbation_name, 0) + 1

        edge_scores = run_pgexplainer(explainer, data, target_node)
        top_k_edges = resolve_top_k(
            total_count=count_undirected_nonloop_edges(data.edge_index),
            fixed_k=args.top_k_edges,
            ratio=args.top_k_edges_ratio,
        )
        topk_e = topk_undirected_edges(edge_scores, data.edge_index, top_k_edges)
        topk_edge_keys = [frozenset(uv) for uv, _ in topk_e]

        matched_edges_set = set(topk_edge_keys).intersection(removed_edges)
        matched_edges = [k for k in topk_edge_keys if k in matched_edges_set]
        has_edge_match = bool(matched_edges)
        edge_metrics = ranking_metrics(topk_edge_keys, removed_edges)
        edge_evaluable += 1
        if has_edge_match:
            edge_matches += 1

        png_path = args.output_dir / (
            f"pert_{entry['graph_id']}_{perturbation_name}"
            f"_base_{base_graph_id}_target_{target_node}_pgexplainer.png"
        )
        visualize_edge_explanation(
            sample,
            edge_scores,
            data.edge_index,
            target_node,
            removed_nodes,
            [uv for uv, _ in topk_e],
            removed_edges,
            matched_edges,
            png_path,
            title=(
                f"perturbed=graph_{entry['graph_id']} ({perturbation_name}) "
                f"| base=graph_{base_graph_id} "
                f"| target={target_node} ({before_label}->{after_label}) "
                f"| pred_orig={id_to_label.get(pred_class_orig, pred_class_orig)}"
            ),
            colorbar_label="PGExplainer edge importance",
        )

        record = {
            "perturbation_name": perturbation_name,
            "perturbed_graph_id": entry["graph_id"],
            "base_graph_id": base_graph_id,
            "perturbed_graph_path": entry["graph_path"].replace("\\", "/"),
            "original_graph_path": str(original_path).replace("\\", "/"),
            "target_node": target_node,
            "label_before": before_label,
            "label_after": after_label,
            "predicted_class_on_original": id_to_label.get(
                pred_class_orig, str(pred_class_orig),
            ),
            "prediction_matches_label_before": prediction_matches,
            "top_k_edges": top_k_edges,
            "removed_nodes": removed_nodes,
            "removed_edges": [sorted(k) for k in removed_edges],
            "topk_important_edges": [
                {"edge": sorted(uv), "score": score} for uv, score in topk_e
            ],
            "matched_removed_edges": [sorted(k) for k in matched_edges],
            "has_edge_match": has_edge_match,
            **prefixed_metrics("edge", edge_metrics),
            "visualization": str(png_path).replace("\\", "/"),
        }
        results.append(record)

        print(
            f"  pert={entry['graph_id']} ({perturbation_name}) "
            f"base={base_graph_id} target={target_node} "
            f"({before_label}->{after_label}) "
            f"removed_edges={[sorted(k) for k in removed_edges]} "
            f"top{top_k_edges}_edges={[sorted(uv) for uv, _ in topk_e]} "
            f"edge_match={'YES' if has_edge_match else 'no'}"
        )

    hit_rate_edges = edge_matches / edge_evaluable if edge_evaluable else 0.0
    edge_metric_records = [
        record for record in results if record.get("edge_relevant_count", 0) > 0
    ]
    edge_summary = summarize_prefixed_metrics(edge_metric_records, "edge")
    summary = {
        "config": {
            "explainer": "PGExplainer",
            "artifact": str(args.artifact).replace("\\", "/"),
            "dataset_dir": str(args.dataset_dir).replace("\\", "/"),
            "n_perturbations": len(results),
            "n_eligible": len(eligible),
            "top_k_edges": args.top_k_edges,
            "top_k_edges_ratio": args.top_k_edges_ratio,
            "pg_epochs": args.pg_epochs,
            "pg_lr": args.pg_lr,
            "pg_train_graphs": len(train_data_list),
            "seed": args.seed,
            "device": str(device),
            "motif": args.motif,
            "perturbation_types": args.perturbation_types,
            "require_correct_prediction": args.require_correct_prediction,
        },
        "counts": type_counts,
        "hit_rate_edges": hit_rate_edges,
        "edge_matches": edge_matches,
        "edge_evaluable": edge_evaluable,
        "skipped_incorrect_prediction": skipped_incorrect_prediction,
        **edge_summary,
        "perturbations": results,
    }
    summary_path = args.output_dir / "summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(
        f"[4/5] Hit-rate edges: {edge_matches}/{edge_evaluable} = {hit_rate_edges:.2%} "
        f"| skipped incorrect-prediction perturbations: {skipped_incorrect_prediction}"
    )
    print(f"[5/5] Summary: {summary_path}")


if __name__ == "__main__":
    main()
