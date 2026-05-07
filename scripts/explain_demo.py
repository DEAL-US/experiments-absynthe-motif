"""Visual explainability demo for a single test graph and target node.

Loads a trained artifact, picks one test graph, runs the requested explainers
on a single target node and saves a PNG per explainer with node + edge
importance side by side.

Run from the repository root:

    python scripts/explain_demo.py --artifact results/.../datasets_residual_gcn.pt
    python scripts/explain_demo.py --artifact ... --graph-index 3 --target-node 5
    python scripts/explain_demo.py --artifact ... --explainers gnnexplainer captum
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib.pyplot as plt  # noqa: E402
import networkx as nx  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch_geometric.data import Data  # noqa: E402
from torch_geometric.explain import (  # noqa: E402
    CaptumExplainer,
    Explainer,
    GNNExplainer,
    GraphMaskExplainer,
    ModelConfig,
    PGExplainer,
)

from gnn_explainers.data import load_graphs, split_graphs  # noqa: E402
from gnn_explainers.explainability.loader import (  # noqa: E402
    graph_sample_to_pyg_data,
    load_artifact,
)


ALL_EXPLAINERS = ("gnnexplainer", "captum", "pgexplainer", "graphmask")

MODEL_CONFIG = ModelConfig(
    mode="multiclass_classification",
    task_level="node",
    return_type="raw",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--artifact", type=Path, required=True,
        help="Path to a .pt artifact (e.g. results/<run>/<dataset>_residual_gcn.pt).",
    )
    parser.add_argument("--graph-index", type=int, default=0)
    parser.add_argument("--target-node", type=int, default=0)
    parser.add_argument(
        "--explainers", nargs="+",
        choices=ALL_EXPLAINERS, default=list(ALL_EXPLAINERS),
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("explanations"),
    )
    return parser.parse_args()


def load_summary(artifact_path: Path) -> dict:
    summary_path = artifact_path.with_name(artifact_path.stem + "_summary.json")
    with summary_path.open(encoding="utf-8") as f:
        return json.load(f)


def infer_dataset_names(summary: dict) -> list[str]:
    names: set[str] = set()
    for split_files in summary["splits"].values():
        for file_path in split_files:
            names.add(file_path.split("/")[0])
    return sorted(names)


def run_gnnexplainer(model: nn.Module, data: Data, target_node: int):
    explainer = Explainer(
        model=model,
        algorithm=GNNExplainer(epochs=200, lr=0.01),
        explanation_type="model",
        node_mask_type="attributes",
        edge_mask_type="object",
        model_config=MODEL_CONFIG,
    )
    return explainer(data.x, data.edge_index, index=target_node, edge_weight=data.edge_weight)


def run_captum_explainer(model: nn.Module, data: Data, target_node: int):
    explainer = Explainer(
        model=model,
        algorithm=CaptumExplainer("IntegratedGradients"),
        explanation_type="model",
        node_mask_type="attributes",
        edge_mask_type=None,
        model_config=MODEL_CONFIG,
    )
    return explainer(data.x, data.edge_index, index=target_node, edge_weight=data.edge_weight)


def run_pgexplainer(model: nn.Module, data: Data, target_node: int, train_data_list: list[Data]):
    explainer = Explainer(
        model=model,
        algorithm=PGExplainer(epochs=30, lr=0.003),
        explanation_type="phenomenon",
        edge_mask_type="object",
        model_config=MODEL_CONFIG,
    )
    for epoch in range(30):
        for train_data in train_data_list:
            for node_idx in range(train_data.num_nodes):
                explainer.algorithm.train(
                    epoch,
                    model,
                    train_data.x,
                    train_data.edge_index,
                    target=train_data.y,
                    index=node_idx,
                    edge_weight=train_data.edge_weight,
                )
    return explainer(
        data.x, data.edge_index, index=target_node, target=data.y,
        edge_weight=data.edge_weight,
    )


def run_graphmask_explainer(model: nn.Module, data: Data, target_node: int, num_layers: int):
    explainer = Explainer(
        model=model,
        algorithm=GraphMaskExplainer(num_layers=num_layers, epochs=10),
        explanation_type="phenomenon",
        node_mask_type="attributes",
        edge_mask_type="object",
        model_config=MODEL_CONFIG,
    )
    return explainer(
        data.x, data.edge_index, index=target_node, target=data.y,
        edge_weight=data.edge_weight,
    )


def visualize_explanation(
    explanation,
    sample_name: str,
    explainer_name: str,
    target_node: int,
    output_dir: Path,
) -> None:
    edge_index = explanation.edge_index.cpu().numpy()
    G = nx.Graph()
    G.add_nodes_from(range(explanation.num_nodes))
    for i in range(edge_index.shape[1]):
        src, dst = int(edge_index[0, i]), int(edge_index[1, i])
        if src < dst:
            G.add_edge(src, dst)

    pos = nx.spring_layout(G, seed=42)
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    ax = axes[0]
    node_mask = getattr(explanation, "node_mask", None)
    if node_mask is not None:
        node_colors = node_mask.sum(dim=-1).cpu().numpy()
    else:
        node_colors = [0.5] * G.number_of_nodes()

    nodes = nx.draw_networkx_nodes(
        G, pos, ax=ax,
        node_color=node_colors, cmap=plt.cm.Reds, node_size=300,
    )
    nx.draw_networkx_edges(G, pos, ax=ax, alpha=0.3)
    nx.draw_networkx_labels(G, pos, ax=ax, font_size=8)
    nx.draw_networkx_nodes(
        G, pos, ax=ax, nodelist=[target_node],
        node_color="none", edgecolors="blue", linewidths=2.5, node_size=350,
    )
    if node_mask is not None:
        plt.colorbar(nodes, ax=ax, label="Node importance")
    ax.set_title(f"{explainer_name} - Node importance")

    ax = axes[1]
    nx.draw_networkx_nodes(G, pos, ax=ax, node_size=200, node_color="lightgray")
    nx.draw_networkx_labels(G, pos, ax=ax, font_size=8)

    edge_mask_tensor = getattr(explanation, "edge_mask", None)
    if edge_mask_tensor is not None:
        edge_mask = edge_mask_tensor.cpu().numpy()
        edge_importance: dict[tuple[int, int], float] = {}
        for i in range(edge_index.shape[1]):
            src, dst = int(edge_index[0, i]), int(edge_index[1, i])
            key = (min(src, dst), max(src, dst))
            edge_importance[key] = max(edge_importance.get(key, 0.0), float(edge_mask[i]))

        edges = list(G.edges())
        weights = [
            edge_importance.get((min(u, v), max(u, v)), 0.0)
            for u, v in edges
        ]
        edge_coll = nx.draw_networkx_edges(
            G, pos, ax=ax,
            edgelist=edges, edge_color=weights,
            edge_cmap=plt.cm.Reds, width=2.0,
        )
        if edge_coll is not None:
            plt.colorbar(edge_coll, ax=ax, label="Edge importance")
    else:
        nx.draw_networkx_edges(G, pos, ax=ax, alpha=0.3)

    nx.draw_networkx_nodes(
        G, pos, ax=ax, nodelist=[target_node],
        node_color="none", edgecolors="blue", linewidths=2.5, node_size=250,
    )
    ax.set_title(f"{explainer_name} - Edge importance")

    safe_name = sample_name.replace("/", "_").replace("\\", "_")
    fig.suptitle(
        f"{explainer_name} | graph={sample_name} | target_node={target_node}",
        fontsize=12,
    )
    fig.tight_layout()

    output_dir.mkdir(parents=True, exist_ok=True)
    save_path = output_dir / f"{safe_name}_{explainer_name}.png"
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {save_path}")


def print_explanation_summary(
    explanation,
    explainer_name: str,
    target_node: int,
) -> None:
    print(f"\n{'='*60}")
    print(f"  {explainer_name}")
    print(f"{'='*60}")

    node_mask = getattr(explanation, "node_mask", None)
    if node_mask is not None:
        node_importance = node_mask.sum(dim=-1)
        top_k = min(10, node_importance.numel())
        values, indices = node_importance.topk(top_k)
        print(f"  Top-{top_k} most important nodes:")
        for idx, val in zip(indices.tolist(), values.tolist()):
            print(f"    node {idx}: {val:.4f}")

    edge_mask = getattr(explanation, "edge_mask", None)
    if edge_mask is not None:
        edge_index = explanation.edge_index
        top_k = min(10, edge_mask.numel())
        values, indices = edge_mask.topk(top_k)
        print(f"  Top-{top_k} most important edges:")
        for i, val in zip(indices.tolist(), values.tolist()):
            src = edge_index[0, i].item()
            dst = edge_index[1, i].item()
            print(f"    ({src} -> {dst}): {val:.4f}")


def main() -> None:
    args = parse_args()

    print(f"Loading artifact: {args.artifact}")
    model, config, label_to_id = load_artifact(args.artifact)
    label_names = [name for name, _ in sorted(label_to_id.items(), key=lambda x: x[1])]
    num_classes = len(label_to_id)
    print(f"  Model: {config['model']} | Classes: {label_names}")

    summary = load_summary(args.artifact)
    dataset_names = infer_dataset_names(summary)
    dataset_dir = Path(config["dataset_dir"])
    print(f"  Datasets: {dataset_names}")

    samples, _ = load_graphs(
        dataset_dir,
        include=dataset_names,
        perturbations=config.get("perturbations"),
    )
    train_samples, _, test_samples = split_graphs(
        samples,
        val_ratio=config["val_ratio"],
        test_ratio=config["test_ratio"],
        seed=config["seed"],
    )

    if args.graph_index >= len(test_samples):
        raise ValueError(
            f"--graph-index {args.graph_index} out of range "
            f"(test set has {len(test_samples)} graphs).",
        )

    sample = test_samples[args.graph_index]
    data = graph_sample_to_pyg_data(sample)
    print(f"  Test graph: {sample.name} ({sample.num_nodes} nodes)")

    if args.target_node >= sample.num_nodes:
        raise ValueError(
            f"--target-node {args.target_node} out of range "
            f"(graph has {sample.num_nodes} nodes).",
        )

    with torch.no_grad():
        logits = model(sample.x, sample.edge_index, edge_weight=sample.edge_weight)
        probs = F.softmax(logits, dim=1)
    pred_class = logits[args.target_node].argmax().item()
    pred_label = label_names[pred_class]
    pred_prob = probs[args.target_node, pred_class].item()
    true_label = label_names[sample.y[args.target_node].item()]
    print(
        f"  Node {args.target_node}: "
        f"predicted={pred_label} ({pred_prob:.2%}), true={true_label}"
    )

    needs_training = {"pgexplainer"} & set(args.explainers)
    train_data_list: list[Data] = []
    if needs_training:
        max_train_graphs = min(50, len(train_samples))
        train_data_list = [
            graph_sample_to_pyg_data(s) for s in train_samples[:max_train_graphs]
        ]
        print(f"  Using {len(train_data_list)} training graphs for explainer training.")

    if "gnnexplainer" in args.explainers:
        print("\nRunning GNNExplainer...")
        exp = run_gnnexplainer(model, data, args.target_node)
        print_explanation_summary(exp, "GNNExplainer", args.target_node)
        visualize_explanation(exp, sample.name, "GNNExplainer", args.target_node, args.output_dir)

    if "captum" in args.explainers:
        print("\nRunning CaptumExplainer (IntegratedGradients)...")
        exp = run_captum_explainer(model, data, args.target_node)
        print_explanation_summary(exp, "CaptumExplainer", args.target_node)
        visualize_explanation(exp, sample.name, "CaptumExplainer", args.target_node, args.output_dir)

    if "pgexplainer" in args.explainers:
        print("\nRunning PGExplainer...")
        exp = run_pgexplainer(model, data, args.target_node, train_data_list)
        print_explanation_summary(exp, "PGExplainer", args.target_node)
        visualize_explanation(exp, sample.name, "PGExplainer", args.target_node, args.output_dir)

    if "graphmask" in args.explainers:
        print("\nRunning GraphMaskExplainer...")
        exp = run_graphmask_explainer(
            model, data, args.target_node, num_layers=config["num_layers"],
        )
        print_explanation_summary(exp, "GraphMaskExplainer", args.target_node)
        visualize_explanation(exp, sample.name, "GraphMaskExplainer", args.target_node, args.output_dir)

    print(f"\nDone. Visualisations saved to {args.output_dir}/")


if __name__ == "__main__":
    main()
