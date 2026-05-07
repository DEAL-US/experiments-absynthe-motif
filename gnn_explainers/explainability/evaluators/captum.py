"""Evaluate Captum (IntegratedGradients) by walking from perturbations to nodes.

For each ``remove_nodes`` perturbation with at least one class-changing node:

1. Pick one class-changing node as the target.
2. Load the original graph, run Captum predicting that target.
3. Compare the top-K most-important nodes against the nodes the perturbation
   removed.

Captum (IntegratedGradients) does not produce edge masks, so only node
matches are evaluated. Outputs JSON summary + PNG per perturbation.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch
import torch.nn as nn
from torch_geometric.data import Data
from torch_geometric.explain import CaptumExplainer, Explainer, ModelConfig

from gnn_explainers.explainability.common import (
    filter_correct_targets,
    prediction_matches_label,
    prefixed_metrics,
    ranking_metrics,
    resolve_top_k,
    summarize_prefixed_metrics,
)
from gnn_explainers.explainability.loader import (
    collect_eligible_perturbations,
    graph_sample_to_pyg_data,
    graphml_to_sample,
    load_artifact,
    resolve_device,
    topk_node_indices,
)
from gnn_explainers.explainability.viz import visualize_node_explanation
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
    parser.add_argument(
        "--n-perturbations",
        type=int,
        default=5,
        help="Number of class-changing remove_nodes perturbations to evaluate.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Fixed number of top nodes to evaluate. Defaults to 5.",
    )
    parser.add_argument(
        "--top-k-ratio",
        type=float,
        default=None,
        help="Fraction of nodes to keep when --top-k is not provided.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Evaluation device. Use 'auto' to prefer CUDA when available.",
    )
    parser.add_argument(
        "--require-correct-prediction",
        action="store_true",
        help=(
            "Only evaluate targets whose model prediction on the original "
            "graph matches label_before."
        ),
    )
    parser.add_argument(
        "--motif",
        type=str,
        default=None,
        help=(
            "Restrict to perturbations whose class-changing target had this "
            "label before the perturbation (e.g. 'house', 'cycle_5', 'star')."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("explanations/captum_eval"),
    )
    args = parser.parse_args()
    if args.top_k is None and args.top_k_ratio is None:
        args.top_k = 5
    return args


def run_captum(model: nn.Module, data: Data, target_node: int) -> torch.Tensor:
    explainer = Explainer(
        model=model,
        algorithm=CaptumExplainer("IntegratedGradients"),
        explanation_type="model",
        node_mask_type="attributes",
        edge_mask_type=None,
        model_config=MODEL_CONFIG,
    )
    if hasattr(explainer.algorithm, "to"):
        explainer.algorithm.to(data.x.device)
    explanation = explainer(
        data.x,
        data.edge_index,
        index=target_node,
        edge_weight=data.edge_weight,
    )
    return explanation.node_mask.abs().sum(dim=-1).detach().cpu()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    rng = random.Random(args.seed)
    device = resolve_device(args.device)

    print(f"[1/4] Loading artifact: {args.artifact}")
    print(f"      Device: {device}")
    model, config, label_to_id = load_artifact(args.artifact, device=device)
    id_to_label = {v: k for k, v in label_to_id.items()}

    metadata_path = args.dataset_dir / "metadata.json"
    with metadata_path.open(encoding="utf-8") as f:
        metadata = json.load(f)

    print(f"[2/4] Filtering perturbations (motif={args.motif})")
    eligible = collect_eligible_perturbations(
        metadata,
        motif=args.motif,
        perturbation_types=("remove_nodes",),
        require_nodes=True,
    )
    if not eligible:
        raise SystemExit(
            "No remove_nodes perturbations with class changes"
            + (f" and motif='{args.motif}'" if args.motif else "")
            + " found."
        )
    print(
        f"[3/4] Evaluating up to {args.n_perturbations}/{len(eligible)} "
        "eligible remove_nodes perturbations"
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict] = []
    matches = 0
    skipped_incorrect_prediction = 0

    candidates = list(eligible)
    rng.shuffle(candidates)

    for item in candidates:
        if len(results) >= args.n_perturbations:
            break
        entry = item["entry"]
        targets = item["targets"]
        removed_nodes = item["removed_nodes"]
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

        scores = run_captum(model, data, target_node)
        top_k_nodes = resolve_top_k(
            total_count=scores.numel(),
            fixed_k=args.top_k,
            ratio=args.top_k_ratio,
        )
        topk = topk_node_indices(scores, top_k_nodes)
        topk_ids = [nid for nid, _ in topk]
        matched = sorted(set(topk_ids).intersection(removed_nodes))
        node_metrics = ranking_metrics(topk_ids, removed_nodes)
        has_match = bool(matched)
        if has_match:
            matches += 1

        png_path = args.output_dir / (
            f"pert_{entry['graph_id']}_base_{base_graph_id}"
            f"_target_{target_node}_captum.png"
        )
        visualize_node_explanation(
            sample,
            scores,
            target_node,
            topk_ids,
            removed_nodes,
            matched,
            png_path,
            title=(
                f"perturbed=graph_{entry['graph_id']} | base=graph_{base_graph_id} "
                f"| target={target_node} ({before_label}->{after_label}) "
                f"| pred_orig={id_to_label.get(pred_class_orig, pred_class_orig)}"
            ),
            colorbar_label="Captum node importance",
        )

        record = {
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
            "removed_nodes": removed_nodes,
            "topk_important_nodes": [
                {"node_id": nid, "score": score, "label": raw_labels[nid]}
                for nid, score in topk
            ],
            "matched_removed_nodes": matched,
            "has_match": has_match,
            **prefixed_metrics("node", node_metrics),
            "visualization": str(png_path).replace("\\", "/"),
        }
        results.append(record)

        print(
            f"  pert={entry['graph_id']} base={base_graph_id} "
            f"target={target_node} ({before_label}->{after_label}) "
            f"removed={removed_nodes} top{top_k_nodes}={topk_ids} "
            f"match={'YES' if has_match else 'no'} {matched if matched else ''}"
        )

    hit_rate = matches / len(results) if results else 0.0
    node_summary = summarize_prefixed_metrics(results, "node")
    summary = {
        "config": {
            "explainer": "CaptumExplainer",
            "artifact": str(args.artifact).replace("\\", "/"),
            "dataset_dir": str(args.dataset_dir).replace("\\", "/"),
            "n_perturbations": len(results),
            "n_eligible": len(eligible),
            "top_k": args.top_k,
            "top_k_ratio": args.top_k_ratio,
            "seed": args.seed,
            "device": str(device),
            "motif": args.motif,
            "require_correct_prediction": args.require_correct_prediction,
        },
        "hit_rate": hit_rate,
        "hit_rate_nodes": hit_rate,
        "node_matches": matches,
        "node_evaluable": len(results),
        "skipped_incorrect_prediction": skipped_incorrect_prediction,
        **node_summary,
        "perturbations": results,
    }
    summary_path = args.output_dir / "summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(
        f"[4/4] Hit-rate nodes: {matches}/{len(results)} = {hit_rate:.2%} "
        f"| skipped incorrect-prediction perturbations: {skipped_incorrect_prediction}"
    )
    print(f"      Summary: {summary_path}")


if __name__ == "__main__":
    main()
