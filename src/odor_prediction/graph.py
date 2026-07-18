from __future__ import annotations

import copy

import numpy as np
import torch
from rdkit import Chem
from sklearn.metrics import average_precision_score
from torch import nn
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import (
    GINEConv,
    global_add_pool,
    global_max_pool,
    global_mean_pool,
)

from odor_prediction.chem import GLOBAL_DESCRIPTOR_NAMES, global_descriptors

ATOM_CARDINALITIES = (119, 11, 11, 9, 2, 9, 2, 9)
BOND_CARDINALITIES = (5, 2, 2, 7)


def _bounded(value: int, maximum: int) -> int:
    return max(0, min(int(value), maximum))


def _atom_features(atom: Chem.Atom) -> list[int]:
    return [
        _bounded(atom.GetAtomicNum(), 118),
        _bounded(atom.GetDegree(), 10),
        _bounded(atom.GetFormalCharge() + 5, 10),
        _bounded(int(atom.GetHybridization()), 8),
        int(atom.GetIsAromatic()),
        _bounded(atom.GetTotalNumHs(), 8),
        int(atom.IsInRing()),
        _bounded(int(atom.GetChiralTag()), 8),
    ]


def _bond_features(bond: Chem.Bond) -> list[int]:
    bond_type = {
        Chem.BondType.SINGLE: 0,
        Chem.BondType.DOUBLE: 1,
        Chem.BondType.TRIPLE: 2,
        Chem.BondType.AROMATIC: 3,
    }.get(bond.GetBondType(), 4)
    return [
        bond_type,
        int(bond.GetIsConjugated()),
        int(bond.IsInRing()),
        _bounded(int(bond.GetStereo()), 6),
    ]


def smiles_to_graph(
    smiles: str,
    target: np.ndarray | None = None,
    molecule_id: str | int | None = None,
    graph_features: np.ndarray | None = None,
) -> Data:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")

    node_features = [_atom_features(atom) for atom in mol.GetAtoms()]
    edges: list[list[int]] = []
    edge_features: list[list[int]] = []
    for bond in mol.GetBonds():
        left, right = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        features = _bond_features(bond)
        edges.extend(([left, right], [right, left]))
        edge_features.extend((features, features))

    edge_index = (
        torch.tensor(edges, dtype=torch.long).t().contiguous()
        if edges
        else torch.empty((2, 0), dtype=torch.long)
    )
    edge_attr = (
        torch.tensor(edge_features, dtype=torch.long)
        if edge_features
        else torch.empty((0, len(BOND_CARDINALITIES)), dtype=torch.long)
    )
    data = Data(
        x=torch.tensor(node_features, dtype=torch.long),
        edge_index=edge_index,
        edge_attr=edge_attr,
    )
    data.smiles = smiles
    data.molecule_id = str(molecule_id if molecule_id is not None else smiles)
    if target is not None:
        data.y = torch.as_tensor(target, dtype=torch.float32).reshape(1, -1)
    if graph_features is not None:
        data.graph_features = torch.as_tensor(
            graph_features, dtype=torch.float32
        ).reshape(1, -1)
    return data


class CategoricalEncoder(nn.Module):
    def __init__(self, cardinalities: tuple[int, ...], hidden_dim: int):
        super().__init__()
        self.embeddings = nn.ModuleList(
            [nn.Embedding(cardinality, hidden_dim) for cardinality in cardinalities]
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        encoded = self.embeddings[0](features[:, 0])
        for column, embedding in enumerate(self.embeddings[1:], start=1):
            encoded = encoded + embedding(features[:, column])
        return encoded


class OdorGINE(nn.Module):
    def __init__(
        self,
        output_dim: int,
        hidden_dim: int = 192,
        layers: int = 4,
        dropout: float = 0.2,
        global_feature_dim: int = len(GLOBAL_DESCRIPTOR_NAMES),
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.global_feature_dim = global_feature_dim
        self.atom_encoder = CategoricalEncoder(ATOM_CARDINALITIES, hidden_dim)
        self.bond_encoder = CategoricalEncoder(BOND_CARDINALITIES, hidden_dim)
        self.convolutions = nn.ModuleList()
        self.normalizations = nn.ModuleList()
        for _ in range(layers):
            mlp = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim * 2),
                nn.SiLU(),
                nn.Linear(hidden_dim * 2, hidden_dim),
            )
            self.convolutions.append(GINEConv(mlp, train_eps=True))
            self.normalizations.append(nn.LayerNorm(hidden_dim))
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 3 + global_feature_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
        )

    @property
    def embedding_dim(self) -> int:
        """Size of the fixed-length per-molecule scent embedding."""
        return self.hidden_dim * 3 + self.global_feature_dim

    def encode(self, batch: Data) -> torch.Tensor:
        """Return the pooled per-graph scent embedding (before the odor head).

        This is the representation reused as a frozen/fine-tuned ingredient
        encoder by the mixture model. Shape: ``[num_graphs, embedding_dim]``.
        """
        nodes = self.atom_encoder(batch.x)
        edges = self.bond_encoder(batch.edge_attr)
        for convolution, normalization in zip(
            self.convolutions, self.normalizations, strict=True
        ):
            update = convolution(nodes, batch.edge_index, edges)
            nodes = normalization(nodes + self.dropout(update))
        pooled = torch.cat(
            [
                global_add_pool(nodes, batch.batch),
                global_mean_pool(nodes, batch.batch),
                global_max_pool(nodes, batch.batch),
            ],
            dim=1,
        )
        return torch.cat([pooled, batch.graph_features], dim=1)

    def forward(self, batch: Data) -> torch.Tensor:
        return self.head(self.encode(batch))


class GINEModel:
    def __init__(
        self,
        hidden_dim: int = 192,
        layers: int = 4,
        dropout: float = 0.2,
        epochs: int = 80,
        batch_size: int = 64,
        learning_rate: float = 3e-4,
        positive_weighting: bool = False,
        seed: int = 42,
        device: str | None = None,
    ):
        self.hidden_dim = hidden_dim
        self.layers = layers
        self.dropout = dropout
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.positive_weighting = positive_weighting
        self.seed = seed
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    def _graphs(
        self, smiles: list[str], targets: np.ndarray | None = None, fit: bool = False
    ) -> list[Data]:
        descriptors = global_descriptors(smiles)
        if fit:
            self.descriptor_mean = descriptors.mean(axis=0)
            self.descriptor_scale = descriptors.std(axis=0)
            self.descriptor_scale[self.descriptor_scale < 1e-6] = 1.0
        descriptors = (descriptors - self.descriptor_mean) / self.descriptor_scale
        return [
            smiles_to_graph(
                value,
                None if targets is None else targets[index],
                molecule_id=index,
                graph_features=descriptors[index],
            )
            for index, value in enumerate(smiles)
        ]

    @staticmethod
    def _macro_auprc(targets: np.ndarray, probabilities: np.ndarray) -> float:
        values = []
        for column in range(targets.shape[1]):
            if 0 < targets[:, column].sum() < len(targets):
                values.append(
                    average_precision_score(targets[:, column], probabilities[:, column])
                )
        return float(np.mean(values))

    def fit(
        self,
        smiles: list[str],
        targets: np.ndarray,
        validation_smiles: list[str],
        validation_targets: np.ndarray,
    ) -> "GINEModel":
        torch.manual_seed(self.seed)
        train_graphs = self._graphs(smiles, targets, fit=True)
        validation_graphs = self._graphs(validation_smiles, validation_targets)
        self.network = OdorGINE(
            output_dim=targets.shape[1],
            hidden_dim=self.hidden_dim,
            layers=self.layers,
            dropout=self.dropout,
        ).to(self.device)
        optimizer = torch.optim.AdamW(
            self.network.parameters(), lr=self.learning_rate, weight_decay=1e-5
        )
        if self.positive_weighting:
            positives = targets.sum(axis=0)
            weights = np.clip((len(targets) - positives) / np.maximum(positives, 1), 1, 20)
            criterion = nn.BCEWithLogitsLoss(
                pos_weight=torch.as_tensor(weights, dtype=torch.float32, device=self.device)
            )
        else:
            criterion = nn.BCEWithLogitsLoss()
        train_loader = DataLoader(
            train_graphs, batch_size=self.batch_size, shuffle=True
        )
        validation_loader = DataLoader(
            validation_graphs, batch_size=self.batch_size, shuffle=False
        )

        best_score = -float("inf")
        best_state = None
        stale_epochs = 0
        for _ in range(self.epochs):
            self.network.train()
            for batch in train_loader:
                batch = batch.to(self.device)
                optimizer.zero_grad()
                loss = criterion(self.network(batch), batch.y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.network.parameters(), 5.0)
                optimizer.step()

            probabilities = self._predict_loader(validation_loader)
            score = self._macro_auprc(validation_targets, probabilities)
            if score > best_score + 1e-4:
                best_score = score
                best_state = copy.deepcopy(self.network.state_dict())
                stale_epochs = 0
            else:
                stale_epochs += 1
                if stale_epochs >= 12:
                    break
        if best_state is not None:
            self.network.load_state_dict(best_state)
        self.network.to("cpu")
        self.device = "cpu"
        return self

    def _predict_loader(self, loader: DataLoader) -> np.ndarray:
        self.network.eval()
        output = []
        with torch.no_grad():
            for batch in loader:
                batch = batch.to(self.device)
                output.append(torch.sigmoid(self.network(batch)).cpu().numpy())
        return np.concatenate(output)

    def predict_proba(self, smiles: list[str]) -> np.ndarray:
        graphs = self._graphs(smiles)
        loader = DataLoader(graphs, batch_size=self.batch_size, shuffle=False)
        self.network.to(self.device)
        probabilities = self._predict_loader(loader)
        self.network.to("cpu")
        return probabilities
