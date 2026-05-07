"""Shared visualization helpers for explainer evaluators.

Three flavours covering all four explainers:

* :func:`visualize_node_explanation` — node mask only (Captum IG).
* :func:`visualize_node_edge_explanation` — node + edge masks (GNNExplainer,
  GraphMaskExplainer).
* :func:`visualize_edge_explanation` — edge mask only (PGExplainer).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import torch

from gnn_explainers.data import GraphSample


def _build_undirected_graph(num_nodes: int, edge_index: torch.Tensor) -> nx.Graph:
    G = nx.Graph()
    G.add_nodes_from(range(num_nodes))
    edge_index = edge_index.cpu().numpy()
    for i in range(edge_index.shape[1]):
        u, v = int(edge_index[0, i]), int(edge_index[1, i])
        if u < v:
            G.add_edge(u, v)
    return G


def _present_edges(G: nx.Graph, edge_keys) -> list[tuple[int, int]]:
    return [
        tuple(sorted(k))
        for k in edge_keys
        if len(k) == 2 and tuple(sorted(k)) in G.edges()
    ]


def _highlight_target_node(G: nx.Graph, pos, ax, target_node: int, size: int = 380) -> None:
    nx.draw_networkx_nodes(
        G, pos, ax=ax, nodelist=[target_node],
        node_color="none", edgecolors="blue", linewidths=2.5, node_size=size,
    )


def _highlight_node_set(
    G: nx.Graph, pos, ax, nodes, color: str, size: int, linewidth: float
) -> None:
    if nodes:
        nx.draw_networkx_nodes(
            G, pos, ax=ax, nodelist=list(nodes),
            node_color="none", edgecolors=color,
            linewidths=linewidth, node_size=size,
        )


def visualize_node_explanation(
    sample: GraphSample,
    scores: torch.Tensor,
    target_node: int,
    topk_ids: list[int],
    removed_nodes: list[int],
    matched_nodes: list[int],
    output_path: Path,
    title: str,
    colorbar_label: str = "Node importance",
) -> None:
    G = _build_undirected_graph(sample.num_nodes, sample.edge_index)
    pos = nx.spring_layout(G, seed=42)
    fig, ax = plt.subplots(figsize=(9, 7))

    nodes = nx.draw_networkx_nodes(
        G, pos, ax=ax, node_color=scores.numpy(),
        cmap=plt.cm.Reds, node_size=320,
    )
    nx.draw_networkx_edges(G, pos, ax=ax, alpha=0.3)
    nx.draw_networkx_labels(G, pos, ax=ax, font_size=8)

    _highlight_target_node(G, pos, ax, target_node)
    _highlight_node_set(G, pos, ax, topk_ids, "green", 440, 2.0)
    _highlight_node_set(G, pos, ax, removed_nodes, "orange", 520, 2.5)
    _highlight_node_set(G, pos, ax, matched_nodes, "purple", 600, 3.0)

    plt.colorbar(nodes, ax=ax, label=colorbar_label)
    ax.set_title(title)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def visualize_node_edge_explanation(
    sample: GraphSample,
    node_scores: torch.Tensor,
    target_node: int,
    topk_node_ids: list[int],
    removed_nodes: list[int],
    matched_nodes: list[int],
    topk_edges: list[tuple[int, int]],
    removed_edges: list[frozenset[int]],
    matched_edges: list[frozenset[int]],
    output_path: Path,
    title: str,
    colorbar_label: str = "Node importance",
) -> None:
    G = _build_undirected_graph(sample.num_nodes, sample.edge_index)
    pos = nx.spring_layout(G, seed=42)
    fig, ax = plt.subplots(figsize=(9, 7))

    nodes = nx.draw_networkx_nodes(
        G, pos, ax=ax, node_color=node_scores.numpy(),
        cmap=plt.cm.Reds, node_size=320,
    )
    nx.draw_networkx_edges(G, pos, ax=ax, alpha=0.25, edge_color="gray")
    nx.draw_networkx_labels(G, pos, ax=ax, font_size=8)

    topk_edge_pairs = [(min(u, v), max(u, v)) for (u, v) in topk_edges]
    topk_edge_pairs = [e for e in topk_edge_pairs if e in G.edges()]
    if topk_edge_pairs:
        nx.draw_networkx_edges(
            G, pos, ax=ax, edgelist=topk_edge_pairs,
            edge_color="green", width=2.0, alpha=0.9,
        )

    removed_edge_pairs = _present_edges(G, removed_edges)
    if removed_edge_pairs:
        nx.draw_networkx_edges(
            G, pos, ax=ax, edgelist=removed_edge_pairs,
            edge_color="orange", width=2.5, style="dashed", alpha=0.9,
        )

    matched_edge_pairs = _present_edges(G, matched_edges)
    if matched_edge_pairs:
        nx.draw_networkx_edges(
            G, pos, ax=ax, edgelist=matched_edge_pairs,
            edge_color="purple", width=3.5, alpha=1.0,
        )

    _highlight_target_node(G, pos, ax, target_node)
    _highlight_node_set(G, pos, ax, topk_node_ids, "green", 440, 2.0)
    _highlight_node_set(G, pos, ax, removed_nodes, "orange", 520, 2.5)
    _highlight_node_set(G, pos, ax, matched_nodes, "purple", 600, 3.0)

    plt.colorbar(nodes, ax=ax, label=colorbar_label)
    ax.set_title(title)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def visualize_edge_explanation(
    sample: GraphSample,
    edge_scores: torch.Tensor,
    edge_index: torch.Tensor,
    target_node: int,
    removed_nodes: list[int],
    topk_edges: list[tuple[int, int]],
    removed_edges: list[frozenset[int]],
    matched_edges: list[frozenset[int]],
    output_path: Path,
    title: str,
    colorbar_label: str = "Edge importance",
) -> None:
    G = nx.Graph()
    G.add_nodes_from(range(sample.num_nodes))

    undirected_score: dict[tuple[int, int], float] = {}
    for i in range(edge_index.shape[1]):
        u = int(edge_index[0, i])
        v = int(edge_index[1, i])
        if u == v:
            continue
        key = (min(u, v), max(u, v))
        s = float(edge_scores[i])
        if key not in undirected_score or s > undirected_score[key]:
            undirected_score[key] = s
    for (u, v) in undirected_score:
        G.add_edge(u, v)

    pos = nx.spring_layout(G, seed=42)
    fig, ax = plt.subplots(figsize=(9, 7))

    edges_for_draw = list(undirected_score.keys())
    edge_colors = [undirected_score[e] for e in edges_for_draw]

    nx.draw_networkx_nodes(G, pos, ax=ax, node_color="lightgray", node_size=320)
    if edges_for_draw:
        nx.draw_networkx_edges(
            G, pos, ax=ax, edgelist=edges_for_draw,
            edge_color=edge_colors, edge_cmap=plt.cm.Reds,
            width=1.5, alpha=0.7,
        )
    nx.draw_networkx_labels(G, pos, ax=ax, font_size=8)

    topk_edge_pairs = [(min(u, v), max(u, v)) for (u, v) in topk_edges]
    topk_edge_pairs = [e for e in topk_edge_pairs if e in G.edges()]
    if topk_edge_pairs:
        nx.draw_networkx_edges(
            G, pos, ax=ax, edgelist=topk_edge_pairs,
            edge_color="green", width=2.0, alpha=0.9,
        )

    removed_edge_pairs = _present_edges(G, removed_edges)
    if removed_edge_pairs:
        nx.draw_networkx_edges(
            G, pos, ax=ax, edgelist=removed_edge_pairs,
            edge_color="orange", width=2.5, style="dashed", alpha=0.9,
        )

    matched_edge_pairs = _present_edges(G, matched_edges)
    if matched_edge_pairs:
        nx.draw_networkx_edges(
            G, pos, ax=ax, edgelist=matched_edge_pairs,
            edge_color="purple", width=3.5, alpha=1.0,
        )

    _highlight_target_node(G, pos, ax, target_node)
    _highlight_node_set(G, pos, ax, removed_nodes, "orange", 520, 2.5)

    if edge_colors:
        sm = plt.cm.ScalarMappable(
            cmap=plt.cm.Reds,
            norm=plt.Normalize(vmin=min(edge_colors), vmax=max(edge_colors)),
        )
        sm.set_array([])
        plt.colorbar(sm, ax=ax, label=colorbar_label)
    ax.set_title(title)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
