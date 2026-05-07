"""Shared helpers used by every explainer evaluator.

Centralizes the boilerplate that used to be duplicated across the four
``evaluate_*.py`` scripts: artifact loading, GraphML -> sample conversion,
metadata walking, top-K selection and PyG ``Data`` conversion.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from pathlib import Path
from torch_geometric.data import Data

from gnn_explainers.data import GraphSample, build_sample, parse_graphml
from gnn_explainers.model import build_model


SUPPORTED_PERTURBATIONS = ("remove_nodes", "remove_edges", "edge_perturbation")


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def resolve_device(device_name: str) -> torch.device:
    if device_name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device_name.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            f"Requested device '{device_name}', but CUDA is not available. "
            "Use '--device auto' or '--device cpu'."
        )
    return torch.device(device_name)


def load_artifact(
    artifact_path: Path,
    device: torch.device | None = None,
) -> tuple[nn.Module, dict[str, object], dict[str, int]]:
    """Load a trained checkpoint and return ``(model, config, label_to_id)``.

    The model is restored in eval mode. Because training and explanation use
    the same ``GCNConv``-based architecture, the state dict loads directly
    (no weight transposition or key renaming).
    """
    device = device or torch.device("cpu")
    checkpoint = torch.load(artifact_path, map_location=device, weights_only=False)
    config = checkpoint["config"]
    label_to_id: dict[str, int] = checkpoint["label_to_id"]
    model = build_model(
        config["model"],
        in_dim=1,
        hidden_dim=config["hidden_dim"],
        out_dim=len(label_to_id),
        num_layers=config["num_layers"],
        dropout=config["dropout"],
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    model.eval()
    return model, config, label_to_id


# ---------------------------------------------------------------------------
# GraphML / sample conversions
# ---------------------------------------------------------------------------

def graphml_to_sample(
    path: Path,
    label_to_id: dict[str, int],
) -> tuple[GraphSample, list[str]]:
    """Parse a GraphML file into a ``GraphSample`` and return the raw labels.

    Unknown labels fall back to class 0 to keep evaluation robust against
    perturbations that may have introduced labels not present at training.
    """
    labels, x, adj = parse_graphml(path)
    safe_label_to_id = label_to_id
    if any(lbl not in label_to_id for lbl in labels):
        safe_label_to_id = {
            lbl: label_to_id.get(lbl, 0) for lbl in set(labels) | label_to_id.keys()
        }
    sample = build_sample(path.stem, labels, x, adj, safe_label_to_id)
    return sample, labels


def graph_sample_to_pyg_data(
    sample: GraphSample,
    device: torch.device | None = None,
) -> Data:
    """Wrap a ``GraphSample`` as a PyG ``Data`` object."""
    data = Data(
        x=sample.x,
        edge_index=sample.edge_index,
        edge_weight=sample.edge_weight,
        y=sample.y,
        num_nodes=sample.num_nodes,
    )
    if device is not None:
        data = data.to(device)
    return data


# ---------------------------------------------------------------------------
# Top-K selection
# ---------------------------------------------------------------------------

def topk_node_indices(scores: torch.Tensor, k: int) -> list[tuple[int, float]]:
    k = min(k, scores.numel())
    if k <= 0:
        return []
    values, indices = torch.topk(scores, k)
    return [(int(i), float(v)) for i, v in zip(indices, values)]


def topk_undirected_edges(
    edge_scores: torch.Tensor,
    edge_index: torch.Tensor,
    k: int,
) -> list[tuple[tuple[int, int], float]]:
    """Return top-K undirected edges, deduplicating across directions.

    ``edge_index`` is bidirectional, so each undirected edge appears twice
    (once per direction). We walk the edges in descending score order,
    skipping self-loops and already-seen pairs, and stop once K unique
    undirected edges have been collected.
    """
    if edge_scores.numel() == 0 or k <= 0:
        return []
    sorted_vals, sorted_idx = torch.sort(edge_scores, descending=True)
    seen: set[frozenset[int]] = set()
    out: list[tuple[tuple[int, int], float]] = []
    for idx, val in zip(sorted_idx.tolist(), sorted_vals.tolist()):
        u = int(edge_index[0, idx])
        v = int(edge_index[1, idx])
        if u == v:
            continue
        key = frozenset((u, v))
        if key in seen:
            continue
        seen.add(key)
        out.append(((u, v), float(val)))
        if len(out) >= k:
            break
    return out


# ---------------------------------------------------------------------------
# Perturbation walking
# ---------------------------------------------------------------------------

def extract_targets(
    info: dict,
    motif: str | None = None,
) -> list[tuple[int, str, str]]:
    """Return the ``(node_id, before, after)`` triples whose class changed.

    If ``motif`` is given, keeps only entries whose ``before`` label equals it.
    """
    targets: list[tuple[int, str, str]] = []
    changed = info.get("changed_nodes", {}) or {}
    for node_id_str, pair in changed.items():
        if not isinstance(pair, list) or len(pair) < 2:
            continue
        before, after = pair[0], pair[1]
        if before == after:
            continue
        if motif is not None and before != motif:
            continue
        targets.append((int(node_id_str), before, after))
    return targets


def extract_removed_nodes_and_edges(
    perturbation_name: str,
    info: dict,
) -> tuple[list[int], list[frozenset[int]]]:
    """Return ``(removed_nodes, removed_edges_undirected)`` for a perturbation."""
    changes = info.get("changes", {}) or {}
    removed_nodes: list[int] = []
    removed_edges: list[frozenset[int]] = []

    if perturbation_name == "remove_nodes":
        for n in changes.get("removed_nodes", []) or []:
            removed_nodes.append(int(n["id"]))
            for e in n.get("edges", []) or []:
                removed_edges.append(frozenset((int(e["u"]), int(e["v"]))))
    elif perturbation_name in ("remove_edges", "edge_perturbation"):
        for e in changes.get("removed_edges", []) or []:
            removed_edges.append(frozenset((int(e["u"]), int(e["v"]))))

    seen: set[frozenset[int]] = set()
    deduped: list[frozenset[int]] = []
    for key in removed_edges:
        if key in seen:
            continue
        seen.add(key)
        deduped.append(key)
    return removed_nodes, deduped


def collect_eligible_perturbations(
    metadata: list[dict],
    *,
    motif: str | None = None,
    perturbation_types: list[str] | tuple[str, ...] = SUPPORTED_PERTURBATIONS,
    require_nodes: bool = False,
    require_edges: bool = False,
) -> list[dict]:
    """Return perturbations that have at least one class-changing target.

    ``require_nodes`` and ``require_edges`` further restrict the result to
    perturbations that have removed nodes or edges respectively. They can be
    combined: pass neither to keep entries with at least one of the two.
    """
    eligible = []
    for entry in metadata:
        name = entry.get("perturbation_name")
        if name not in perturbation_types:
            continue
        info = entry.get("perturbation_info", {})
        targets = extract_targets(info, motif=motif)
        if not targets:
            continue
        removed_nodes, removed_edges = extract_removed_nodes_and_edges(name, info)
        if require_nodes and not removed_nodes:
            continue
        if require_edges and not removed_edges:
            continue
        if not require_nodes and not require_edges:
            if not removed_nodes and not removed_edges:
                continue
        eligible.append(
            {
                "entry": entry,
                "targets": targets,
                "removed_nodes": removed_nodes,
                "removed_edges": removed_edges,
            }
        )
    return eligible
