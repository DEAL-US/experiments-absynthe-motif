"""Evaluate GraphMaskExplainer by walking from perturbations to nodes/edges.

GraphMaskExplainer produces both ``node_mask`` and ``edge_mask``. Unlike
PGExplainer, no separate training phase is required: the internal
optimization runs inside the ``forward`` call. We do however need to pass
``num_layers`` (the message-passing depth) at construction time.

Supports the same three perturbation types as ``gnnexplainer``: ``remove_nodes``,
``remove_edges``, ``edge_perturbation``.

Outputs a JSON summary plus one PNG per perturbation.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch
import torch.nn as nn
from torch_geometric.data import Data
from torch_geometric.explain import Explainer, GraphMaskExplainer, ModelConfig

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
    topk_node_indices,
    topk_undirected_edges,
)
from gnn_explainers.explainability.viz import visualize_node_edge_explanation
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
    parser.add_argument("--top-k", type=int, default=None, help="Defaults to 5.")
    parser.add_argument("--top-k-edges", type=int, default=None)
    parser.add_argument("--top-k-ratio", type=float, default=None)
    parser.add_argument("--top-k-edges-ratio", type=float, default=None)
    parser.add_argument(
        "--gm-epochs",
        type=int,
        default=10,
        help="Internal training epochs for GraphMaskExplainer.",
    )
    parser.add_argument(
        "--gm-lr",
        type=float,
        default=0.01,
        help="Learning rate for GraphMaskExplainer's internal optimizer.",
    )
    parser.add_argument(
        "--gm-num-layers",
        type=int,
        default=None,
        help="Layer count for the model being explained. Defaults to config['num_layers'].",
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
        default=Path("explanations/graphmask_eval"),
    )
    args = parser.parse_args()
    if args.top_k is None and args.top_k_ratio is None:
        args.top_k = 5
    return args


def run_graphmask(
    model: nn.Module,
    data: Data,
    target_node: int,
    num_layers: int,
    epochs: int,
    lr: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    explainer = Explainer(
        model=model,
        algorithm=GraphMaskExplainer(
            num_layers=num_layers, epochs=epochs, lr=lr, log=False,
        ),
        explanation_type="phenomenon",
        node_mask_type="attributes",
        edge_mask_type="object",
        model_config=MODEL_CONFIG,
    )
    explainer.algorithm.to(data.x.device)
    explanation = explainer(
        data.x,
        data.edge_index,
        index=target_node,
        target=data.y,
        edge_weight=data.edge_weight,
    )
    node_scores = explanation.node_mask.abs().sum(dim=-1).detach().cpu()
    edge_scores = explanation.edge_mask.detach().cpu()
    return node_scores, edge_scores


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    rng = random.Random(args.seed)
    device = resolve_device(args.device)

    print(f"[1/4] Loading artifact: {args.artifact}")
    print(f"      Device: {device}")
    model, config, label_to_id = load_artifact(args.artifact, device=device)
    id_to_label = {v: k for k, v in label_to_id.items()}

    num_layers = (
        args.gm_num_layers
        if args.gm_num_layers is not None
        else int(config["num_layers"])
    )

    metadata_path = args.dataset_dir / "metadata.json"
    with metadata_path.open(encoding="utf-8") as f:
        metadata = json.load(f)

    eligible = collect_eligible_perturbations(
        metadata,
        motif=args.motif,
        perturbation_types=args.perturbation_types,
    )
    if not eligible:
        raise SystemExit(
            "No perturbations with class changes"
            + (f" and motif='{args.motif}'" if args.motif else "")
            + f" found among types {args.perturbation_types}."
        )
    print(
        f"[2/4] Evaluating up to {args.n_perturbations}/{len(eligible)} "
        "eligible perturbations"
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict] = []
    node_matches = 0
    edge_matches = 0
    node_evaluable = 0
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

        sample, raw_labels = graphml_to_sample(original_path, label_to_id)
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

        node_scores, edge_scores = run_graphmask(
            model, data, target_node,
            num_layers=num_layers,
            epochs=args.gm_epochs, lr=args.gm_lr,
        )

        edge_ratio = (
            args.top_k_edges_ratio
            if args.top_k_edges_ratio is not None
            else args.top_k_ratio
        )
        top_k_nodes = resolve_top_k(
            total_count=node_scores.numel(),
            fixed_k=args.top_k,
            ratio=args.top_k_ratio,
        )
        top_k_edges = resolve_top_k(
            total_count=count_undirected_nonloop_edges(data.edge_index),
            fixed_k=args.top_k_edges if args.top_k_edges is not None else args.top_k,
            ratio=edge_ratio,
        )

        topk_n = topk_node_indices(node_scores, top_k_nodes)
        topk_node_ids = [nid for nid, _ in topk_n]
        topk_e = topk_undirected_edges(edge_scores, data.edge_index, top_k_edges)
        topk_edge_keys = [frozenset(uv) for uv, _ in topk_e]

        matched_nodes = sorted(set(topk_node_ids).intersection(removed_nodes))
        matched_edges_set = set(topk_edge_keys).intersection(removed_edges)
        matched_edges = [k for k in topk_edge_keys if k in matched_edges_set]

        has_node_match = bool(matched_nodes)
        has_edge_match = bool(matched_edges)
        node_metrics = ranking_metrics(topk_node_ids, removed_nodes) if removed_nodes else None
        edge_metrics = ranking_metrics(topk_edge_keys, removed_edges) if removed_edges else None
        if removed_nodes:
            node_evaluable += 1
            if has_node_match:
                node_matches += 1
        if removed_edges:
            edge_evaluable += 1
            if has_edge_match:
                edge_matches += 1

        png_path = args.output_dir / (
            f"pert_{entry['graph_id']}_{perturbation_name}"
            f"_base_{base_graph_id}_target_{target_node}_graphmask.png"
        )
        visualize_node_edge_explanation(
            sample,
            node_scores,
            target_node,
            topk_node_ids,
            removed_nodes,
            matched_nodes,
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
            colorbar_label="GraphMask node importance",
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
            "top_k_nodes": top_k_nodes,
            "top_k_edges": top_k_edges,
            "removed_nodes": removed_nodes,
            "removed_edges": [sorted(k) for k in removed_edges],
            "topk_important_nodes": [
                {"node_id": nid, "score": score, "label": raw_labels[nid]}
                for nid, score in topk_n
            ],
            "topk_important_edges": [
                {"edge": sorted(uv), "score": score} for uv, score in topk_e
            ],
            "matched_removed_nodes": matched_nodes,
            "matched_removed_edges": [sorted(k) for k in matched_edges],
            "has_node_match": has_node_match,
            "has_edge_match": has_edge_match,
            "visualization": str(png_path).replace("\\", "/"),
        }
        if node_metrics is not None:
            record.update(prefixed_metrics("node", node_metrics))
        if edge_metrics is not None:
            record.update(prefixed_metrics("edge", edge_metrics))
        results.append(record)

        print(
            f"  pert={entry['graph_id']} ({perturbation_name}) "
            f"base={base_graph_id} target={target_node} "
            f"({before_label}->{after_label}) "
            f"removed_nodes={removed_nodes} top{top_k_nodes}_nodes={topk_node_ids} "
            f"node_match={'YES' if has_node_match else 'no'} "
            f"| removed_edges={[sorted(k) for k in removed_edges]} "
            f"top{top_k_edges}_edges={[sorted(uv) for uv, _ in topk_e]} "
            f"edge_match={'YES' if has_edge_match else 'no'}"
        )

    hit_rate_nodes = node_matches / node_evaluable if node_evaluable else 0.0
    hit_rate_edges = edge_matches / edge_evaluable if edge_evaluable else 0.0
    node_metric_records = [
        record for record in results if record.get("node_relevant_count", 0) > 0
    ]
    edge_metric_records = [
        record for record in results if record.get("edge_relevant_count", 0) > 0
    ]
    node_summary = summarize_prefixed_metrics(node_metric_records, "node")
    edge_summary = summarize_prefixed_metrics(edge_metric_records, "edge")
    summary = {
        "config": {
            "explainer": "GraphMaskExplainer",
            "artifact": str(args.artifact).replace("\\", "/"),
            "dataset_dir": str(args.dataset_dir).replace("\\", "/"),
            "n_perturbations": len(results),
            "n_eligible": len(eligible),
            "top_k_nodes": args.top_k,
            "top_k_edges": args.top_k_edges if args.top_k_edges is not None else args.top_k,
            "top_k_ratio": args.top_k_ratio,
            "top_k_edges_ratio": (
                args.top_k_edges_ratio
                if args.top_k_edges_ratio is not None
                else args.top_k_ratio
            ),
            "gm_epochs": args.gm_epochs,
            "gm_lr": args.gm_lr,
            "gm_num_layers": num_layers,
            "seed": args.seed,
            "device": str(device),
            "motif": args.motif,
            "perturbation_types": args.perturbation_types,
            "require_correct_prediction": args.require_correct_prediction,
        },
        "counts": type_counts,
        "hit_rate_nodes": hit_rate_nodes,
        "hit_rate_edges": hit_rate_edges,
        "node_matches": node_matches,
        "node_evaluable": node_evaluable,
        "edge_matches": edge_matches,
        "edge_evaluable": edge_evaluable,
        "skipped_incorrect_prediction": skipped_incorrect_prediction,
        **node_summary,
        **edge_summary,
        "perturbations": results,
    }
    summary_path = args.output_dir / "summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(
        f"[3/4] Hit-rate nodes: {node_matches}/{node_evaluable} = {hit_rate_nodes:.2%} "
        f"| Hit-rate edges: {edge_matches}/{edge_evaluable} = {hit_rate_edges:.2%} "
        f"| skipped incorrect-prediction perturbations: {skipped_incorrect_prediction}"
    )
    print(f"[4/4] Summary: {summary_path}")


if __name__ == "__main__":
    main()
