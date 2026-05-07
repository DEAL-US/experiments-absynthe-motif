from __future__ import annotations

import math
from collections.abc import Hashable, Iterable, Sequence
from typing import Any


def resolve_top_k(
    total_count: int,
    fixed_k: int | None,
    ratio: float | None,
) -> int:
    if total_count <= 0:
        return 0
    if fixed_k is not None:
        if fixed_k < 0:
            raise ValueError("top-k must be greater than or equal to 0.")
        return min(fixed_k, total_count)
    if ratio is None:
        raise ValueError("Either a fixed top-k or a top-k ratio must be provided.")
    if ratio <= 0 or ratio > 1:
        raise ValueError("top-k ratio must be in the interval (0, 1].")
    return max(1, min(total_count, int(math.ceil(total_count * ratio))))


def count_undirected_nonloop_edges(edge_index: Any) -> int:
    seen: set[frozenset[int]] = set()
    for idx in range(edge_index.shape[1]):
        u = int(edge_index[0, idx])
        v = int(edge_index[1, idx])
        if u == v:
            continue
        seen.add(frozenset((u, v)))
    return len(seen)


def prediction_matches_label(pred_class: int, label: str, label_to_id: dict[str, int]) -> bool:
    expected = label_to_id.get(label)
    return expected is not None and pred_class == expected


def filter_correct_targets(
    targets: Sequence[tuple[int, str, str]],
    predictions: Sequence[int],
    label_to_id: dict[str, int],
) -> list[tuple[int, str, str]]:
    return [
        (node_id, before, after)
        for node_id, before, after in targets
        if node_id < len(predictions)
        and prediction_matches_label(predictions[node_id], before, label_to_id)
    ]


def ranking_metrics(
    selected: Iterable[Hashable],
    relevant: Iterable[Hashable],
) -> dict[str, Any]:
    selected_list = list(selected)
    relevant_set = set(relevant)
    matches = [item for item in selected_list if item in relevant_set]

    n_relevant = len(relevant_set)
    n_matches = len(matches)

    return {
        "hit_at_k": 1.0 if n_matches > 0 else 0.0,
        "matches_count": n_matches,
        "relevant_count": n_relevant,
    }


def prefixed_metrics(prefix: str, metrics: dict[str, Any]) -> dict[str, Any]:
    return {f"{prefix}_{key}": value for key, value in metrics.items()}


def summarize_prefixed_metrics(
    records: Sequence[dict[str, Any]],
    prefix: str,
) -> dict[str, Any]:
    metric_names = ["hit_at_k"]
    summary: dict[str, Any] = {}
    for name in metric_names:
        key = f"{prefix}_{name}"
        values = [
            float(record[key])
            for record in records
            if record.get(key) is not None
        ]
        summary[key] = sum(values) / len(values) if values else None
    return summary
