"""Set-of-graphs mixture model: predict perfume accords from ingredient graphs.

A perfume is represented as an *unordered set* of molecular graphs (the union
of the molecule bags produced by ``formulation.perfume_molecule_bag``). Each
molecule is encoded to a fixed-size scent embedding by the pretrained
single-molecule GNN (``graph.OdorGINE.encode``), which acts as a shared,
transferable ingredient encoder. A permutation-invariant aggregator collapses
the variable-size set into one perfume vector, and a multi-label head predicts
the main accords.

Pipeline::

    {SMILES_1 ... SMILES_n}                  # one perfume's molecule bag
        -> OdorGINE.encode  (shared, pretrained)   -> z_1 ... z_n  in R^d
        -> + position/note embedding                -> h_1 ... h_n
        -> Set-Transformer / attention pooling      -> perfume vector u in R^d
        -> MLP + sigmoid                            -> P(accord | perfume)

The aggregator is attention-based (Set Transformer PMA) rather than a plain
Deep Sets sum, because accords emerge from *interactions* between ingredients
and attention weights give per-ingredient attribution ("which molecule drove
the 'amber' accord"). ``DeepSetsPool`` is provided as a cheaper baseline.
"""

from __future__ import annotations

import torch
from torch import nn
from torch_geometric.data import Batch, Data
from torch_geometric.utils import to_dense_batch

from odor_prediction.graph import OdorGINE

POSITIONS = ("top", "middle", "base")
POSITION_INDEX = {name: i for i, name in enumerate(POSITIONS)}


class DeepSetsPool(nn.Module):
    """Permutation-invariant baseline: MLP per element, then mean+max, then MLP."""

    def __init__(self, dim: int, dropout: float = 0.1):
        super().__init__()
        self.phi = nn.Sequential(
            nn.Linear(dim, dim), nn.SiLU(), nn.Dropout(dropout), nn.Linear(dim, dim)
        )
        self.rho = nn.Sequential(nn.Linear(dim * 2, dim), nn.SiLU())

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        h = self.phi(x) * mask.unsqueeze(-1)
        counts = mask.sum(dim=1, keepdim=True).clamp(min=1)
        mean = h.sum(dim=1) / counts
        masked = h.masked_fill(~mask.unsqueeze(-1), float("-inf"))
        maximum = masked.max(dim=1).values
        maximum = torch.nan_to_num(maximum, neginf=0.0)
        return self.rho(torch.cat([mean, maximum], dim=1))


class AttentionPool(nn.Module):
    """Set Transformer pooling-by-multihead-attention (PMA) with one seed query.

    A learned query attends over the ingredient embeddings, so the perfume
    vector is a content-weighted blend of its molecules. ``attention`` weights
    are returned for interpretability.
    """

    def __init__(self, dim: int, heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.seed = nn.Parameter(torch.randn(1, 1, dim))
        self.attention = nn.MultiheadAttention(
            dim, heads, dropout=dropout, batch_first=True
        )
        self.norm = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 2), nn.SiLU(), nn.Dropout(dropout), nn.Linear(dim * 2, dim)
        )

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        query = self.seed.expand(x.size(0), -1, -1)
        pooled, weights = self.attention(
            query, x, x, key_padding_mask=~mask, need_weights=True
        )
        pooled = pooled.squeeze(1)
        pooled = self.norm(pooled + self.ffn(pooled))
        return pooled, weights.squeeze(1)


class MixtureAccordModel(nn.Module):
    """Encode a set of molecular graphs and predict multi-label accords."""

    def __init__(
        self,
        encoder: OdorGINE,
        num_accords: int,
        projection_dim: int = 256,
        aggregator: str = "attention",
        heads: int = 4,
        dropout: float = 0.2,
        freeze_encoder: bool = True,
        use_position: bool = True,
    ):
        super().__init__()
        self.encoder = encoder
        self.freeze_encoder = freeze_encoder
        if freeze_encoder:
            for parameter in self.encoder.parameters():
                parameter.requires_grad = False

        self.project = nn.Sequential(
            nn.Linear(encoder.embedding_dim, projection_dim),
            nn.LayerNorm(projection_dim),
            nn.SiLU(),
        )
        self.use_position = use_position
        if use_position:
            self.position_embedding = nn.Embedding(len(POSITIONS), projection_dim)

        self.aggregator_name = aggregator
        if aggregator == "attention":
            self.pool = AttentionPool(projection_dim, heads=heads, dropout=dropout)
        elif aggregator == "deepsets":
            self.pool = DeepSetsPool(projection_dim, dropout=dropout)
        else:
            raise ValueError(f"Unknown aggregator: {aggregator}")

        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(projection_dim, projection_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(projection_dim, num_accords),
        )

    def encode_ingredients(self, graphs: Batch) -> torch.Tensor:
        context = torch.no_grad() if self.freeze_encoder else torch.enable_grad()
        with context:
            embeddings = self.encoder.encode(graphs)
        return embeddings

    def forward_from_embeddings(
        self,
        embeddings: torch.Tensor,
        perfume_index: torch.Tensor,
        positions: torch.Tensor | None = None,
        return_attention: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Aggregate precomputed scent embeddings into accord logits."""
        z = self.project(embeddings)
        if self.use_position and positions is not None:
            z = z + self.position_embedding(positions)

        dense, mask = to_dense_batch(z, perfume_index)
        if self.aggregator_name == "attention":
            pooled, attention = self.pool(dense, mask)
        else:
            pooled, attention = self.pool(dense, mask), None
        logits = self.head(pooled)
        if return_attention:
            return logits, attention
        return logits

    def forward(
        self,
        graphs: Batch,
        perfume_index: torch.Tensor,
        positions: torch.Tensor | None = None,
        return_attention: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Args:
        graphs: PyG ``Batch`` of *all* molecules across the perfume minibatch.
        perfume_index: ``[num_molecules]`` mapping each graph to its perfume row.
        positions: ``[num_molecules]`` top/middle/base index per molecule.
        """
        return self.forward_from_embeddings(
            self.encode_ingredients(graphs),
            perfume_index,
            positions,
            return_attention=return_attention,
        )


def collate_perfume_bags(
    bags: list[list[tuple[str, str, str]]],
    graph_of_smiles: dict[str, Data],
) -> tuple[Batch, torch.Tensor, torch.Tensor]:
    """Flatten a minibatch of molecule bags into a single PyG batch.

    Returns the graph batch, the perfume index per molecule, and the
    top/middle/base position index per molecule. Bags are deduplicated so an
    ingredient shared by several notes is encoded once per perfume.
    """
    graphs: list[Data] = []
    perfume_index: list[int] = []
    positions: list[int] = []
    for row, triples in enumerate(bags):
        seen: set[str] = set()
        for position, _note, smiles in triples:
            if smiles in seen or smiles not in graph_of_smiles:
                continue
            seen.add(smiles)
            graphs.append(graph_of_smiles[smiles])
            perfume_index.append(row)
            positions.append(POSITION_INDEX.get(position, 0))
    batch = Batch.from_data_list(graphs)
    return (
        batch,
        torch.tensor(perfume_index, dtype=torch.long),
        torch.tensor(positions, dtype=torch.long),
    )
