"""GNN architectures used for node classification.

Both architectures use ``torch_geometric.nn.GCNConv`` so that trained
checkpoints can be loaded directly into a model that the PyG explainers can
consume — no parallel model definitions and no weight transposition.

The convolutions are configured with ``normalize=False`` and
``add_self_loops=False`` because the adjacency normalization (and the self
loops) are baked into ``edge_weight`` during data loading
(see :mod:`gnn_explainers.data`).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv


AVAILABLE_MODELS = ("gcn", "residual_gcn")


def _make_conv(in_dim: int, out_dim: int) -> GCNConv:
    return GCNConv(in_dim, out_dim, normalize=False, add_self_loops=False)


class NodeGCN(nn.Module):
    """Plain stacked GCN."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        num_layers: int = 3,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        if num_layers < 2:
            raise ValueError("num_layers must be at least 2.")

        dims = [in_dim] + [hidden_dim] * (num_layers - 1) + [out_dim]
        self.convs = nn.ModuleList(
            _make_conv(dims[idx], dims[idx + 1]) for idx in range(len(dims) - 1)
        )
        self.dropout = dropout

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        for layer_idx, conv in enumerate(self.convs):
            x = conv(x, edge_index, edge_weight=edge_weight)
            if layer_idx < len(self.convs) - 1:
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
        return x


class ResidualNodeGCN(nn.Module):
    """Deep GCN with residual blocks and LayerNorm.

    Architecture: ``input_conv`` -> (N - 2) residual blocks (conv + LayerNorm
    + ReLU + dropout + skip connection) -> ``output_conv``.
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        num_layers: int = 6,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        if num_layers < 4:
            raise ValueError("num_layers must be at least 4 for ResidualNodeGCN.")

        self.input_conv = _make_conv(in_dim, hidden_dim)
        self.residual_convs = nn.ModuleList(
            _make_conv(hidden_dim, hidden_dim) for _ in range(num_layers - 2)
        )
        self.residual_norms = nn.ModuleList(
            nn.LayerNorm(hidden_dim) for _ in range(num_layers - 2)
        )
        self.output_conv = _make_conv(hidden_dim, out_dim)
        self.dropout = dropout

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        x = self.input_conv(x, edge_index, edge_weight=edge_weight)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)

        for conv, norm in zip(self.residual_convs, self.residual_norms):
            residual = x
            x = conv(x, edge_index, edge_weight=edge_weight)
            x = norm(x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
            x = residual + x

        return self.output_conv(x, edge_index, edge_weight=edge_weight)


def build_model(
    model_name: str,
    *,
    in_dim: int,
    hidden_dim: int,
    out_dim: int,
    num_layers: int,
    dropout: float,
) -> nn.Module:
    if model_name == "gcn":
        return NodeGCN(
            in_dim=in_dim,
            hidden_dim=hidden_dim,
            out_dim=out_dim,
            num_layers=num_layers,
            dropout=dropout,
        )

    if model_name == "residual_gcn":
        return ResidualNodeGCN(
            in_dim=in_dim,
            hidden_dim=hidden_dim,
            out_dim=out_dim,
            num_layers=num_layers,
            dropout=dropout,
        )

    raise ValueError(f"Unsupported model: {model_name}")
