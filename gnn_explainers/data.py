"""GraphML loading and dataset assembly.

``GraphSample`` stores ``edge_index`` and ``edge_weight`` (computed once from
the symmetrically normalized adjacency ``D^(-1/2) (A + I) D^(-1/2)``), so the
model can call ``GCNConv`` directly without re-normalizing.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree as ET

import torch


GRAPHML_NS = {"g": "http://graphml.graphdrawing.org/xmlns"}


@dataclass
class GraphSample:
    name: str
    x: torch.Tensor
    edge_index: torch.Tensor
    edge_weight: torch.Tensor
    y: torch.Tensor

    @property
    def num_nodes(self) -> int:
        return int(self.y.numel())


def normalize_adjacency(adj: torch.Tensor) -> torch.Tensor:
    num_nodes = adj.size(0)
    adj_hat = adj + torch.eye(num_nodes, dtype=torch.float32)
    degree = adj_hat.sum(dim=1)
    deg_inv_sqrt = degree.pow(-0.5)
    deg_inv_sqrt[torch.isinf(deg_inv_sqrt)] = 0.0
    return deg_inv_sqrt.unsqueeze(1) * adj_hat * deg_inv_sqrt.unsqueeze(0)


def adjacency_to_edges(adj_norm: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (edge_index, edge_weight) from a dense normalized adjacency."""
    edge_index = adj_norm.nonzero(as_tuple=False).t().contiguous()
    edge_weight = adj_norm[edge_index[0], edge_index[1]].contiguous()
    return edge_index, edge_weight


def parse_graphml(path: Path) -> tuple[list[str], torch.Tensor, torch.Tensor]:
    root = ET.parse(path).getroot()

    key_to_name: dict[str, str] = {}
    for key_elem in root.findall("g:key", GRAPHML_NS):
        key_id = key_elem.attrib.get("id")
        attr_name = key_elem.attrib.get("attr.name")
        if key_id and attr_name:
            key_to_name[key_id] = attr_name

    graph_elem = root.find("g:graph", GRAPHML_NS)
    if graph_elem is None:
        raise ValueError(f"Graph element not found in {path}.")

    node_ids: list[str] = []
    labels: list[str] = []
    for node_elem in graph_elem.findall("g:node", GRAPHML_NS):
        node_id = node_elem.attrib["id"]
        attrs: dict[str, str] = {}
        for data_elem in node_elem.findall("g:data", GRAPHML_NS):
            key = data_elem.attrib.get("key", "")
            attr_name = key_to_name.get(key, key)
            attrs[attr_name] = (data_elem.text or "").strip()

        label = attrs.get("label")
        if not label:
            raise ValueError(f"Node {node_id} in {path} is missing the 'label' attribute.")

        node_ids.append(node_id)
        labels.append(label)

    node_to_idx = {node_id: idx for idx, node_id in enumerate(node_ids)}
    num_nodes = len(node_ids)

    adj = torch.zeros((num_nodes, num_nodes), dtype=torch.float32)
    for edge_elem in graph_elem.findall("g:edge", GRAPHML_NS):
        source = edge_elem.attrib["source"]
        target = edge_elem.attrib["target"]
        source_idx = node_to_idx[source]
        target_idx = node_to_idx[target]
        adj[source_idx, target_idx] = 1.0
        adj[target_idx, source_idx] = 1.0

    # Constant node feature x = 1.0 forces the model to rely on graph
    # structure rather than attributes.
    x = torch.ones((num_nodes, 1), dtype=torch.float32)

    return labels, x, adj


def build_sample(
    name: str,
    labels: list[str],
    x: torch.Tensor,
    adj: torch.Tensor,
    label_to_id: dict[str, int],
) -> GraphSample:
    adj_norm = normalize_adjacency(adj)
    edge_index, edge_weight = adjacency_to_edges(adj_norm)
    y = torch.tensor([label_to_id[label] for label in labels], dtype=torch.long)
    return GraphSample(
        name=name, x=x, edge_index=edge_index, edge_weight=edge_weight, y=y,
    )


def _has_graphml(directory: Path) -> bool:
    return any(directory.glob("*.graphml"))


def discover_graph_dirs(
    dataset_dir: Path,
    include: Sequence[str] | None = None,
    perturbations: Sequence[str] | None = None,
) -> list[tuple[str, Path]]:
    if not dataset_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}.")

    motif_dirs = sorted(path for path in dataset_dir.iterdir() if path.is_dir())
    available_motifs = {path.name: path for path in motif_dirs}

    if include is None:
        selected_motifs = motif_dirs
    else:
        missing = [name for name in include if name not in available_motifs]
        if missing:
            raise FileNotFoundError(
                f"Datasets not found under {dataset_dir}: {missing}. "
                f"Available: {sorted(available_motifs)}."
            )
        selected_motifs = [available_motifs[name] for name in include]

    discovered: list[tuple[str, Path]] = []
    for motif_dir in selected_motifs:
        sub_dirs = sorted(path for path in motif_dir.iterdir() if path.is_dir())
        available_subs = {path.name: path for path in sub_dirs if _has_graphml(path)}

        if not available_subs:
            raise FileNotFoundError(
                f"No subdirectories with .graphml files were found in {motif_dir}."
            )

        if perturbations is None:
            selected_subs = sorted(available_subs.items())
        else:
            missing_subs = [name for name in perturbations if name not in available_subs]
            if missing_subs:
                raise FileNotFoundError(
                    f"Perturbations not found under {motif_dir}: {missing_subs}. "
                    f"Available: {sorted(available_subs)}."
                )
            selected_subs = [(name, available_subs[name]) for name in perturbations]

        for sub_name, sub_path in selected_subs:
            discovered.append((f"{motif_dir.name}/{sub_name}", sub_path))

    return discovered


def load_graphs(
    dataset_dir: Path,
    include: Sequence[str] | None = None,
    perturbations: Sequence[str] | None = None,
) -> tuple[list[GraphSample], dict[str, int]]:
    raw_graphs: list[tuple[str, list[str], torch.Tensor, torch.Tensor]] = []
    all_labels: set[str] = set()

    for dataset_name, graph_dir in discover_graph_dirs(
        dataset_dir, include=include, perturbations=perturbations
    ):
        graph_paths = sorted(graph_dir.glob("*.graphml"))
        if not graph_paths:
            raise FileNotFoundError(f"No .graphml files found in {graph_dir}.")

        for graph_path in graph_paths:
            labels, x, adj = parse_graphml(graph_path)
            all_labels.update(labels)
            raw_graphs.append((f"{dataset_name}/{graph_path.name}", labels, x, adj))

    label_to_id = {label: idx for idx, label in enumerate(sorted(all_labels))}
    samples = [
        build_sample(name, labels, x, adj, label_to_id)
        for name, labels, x, adj in raw_graphs
    ]
    return samples, label_to_id


def split_graphs(
    samples: list[GraphSample],
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> tuple[list[GraphSample], list[GraphSample], list[GraphSample]]:
    if len(samples) < 3:
        raise ValueError("At least three graphs are required for train/val/test splits.")
    if val_ratio <= 0 or test_ratio <= 0:
        raise ValueError("val_ratio and test_ratio must be greater than 0.")
    if val_ratio + test_ratio >= 1:
        raise ValueError("val_ratio + test_ratio must be lower than 1.")

    indices = list(range(len(samples)))
    random.Random(seed).shuffle(indices)

    val_count = max(1, int(round(len(samples) * val_ratio)))
    test_count = max(1, int(round(len(samples) * test_ratio)))
    if val_count + test_count >= len(samples):
        val_count = 1
        test_count = 1

    train_count = len(samples) - val_count - test_count
    if train_count < 1:
        raise ValueError("Not enough graphs left for training after the split.")

    train_idx = indices[:train_count]
    val_idx = indices[train_count : train_count + val_count]
    test_idx = indices[train_count + val_count :]

    return (
        [samples[idx] for idx in train_idx],
        [samples[idx] for idx in val_idx],
        [samples[idx] for idx in test_idx],
    )
