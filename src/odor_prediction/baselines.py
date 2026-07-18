from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import torch
from rdkit import DataStructs
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from odor_prediction.chem import (
    fingerprint_matrix,
    global_descriptors,
    morgan_fingerprints,
)


class PrevalenceModel:
    def fit(self, smiles: list[str], targets: np.ndarray) -> "PrevalenceModel":
        self.probabilities = targets.mean(axis=0).astype(np.float32)
        return self

    def predict_proba(self, smiles: list[str]) -> np.ndarray:
        return np.tile(self.probabilities, (len(smiles), 1))


class TanimotoKNNModel:
    def __init__(self, neighbors: int = 10):
        self.neighbors = neighbors

    def fit(self, smiles: list[str], targets: np.ndarray) -> "TanimotoKNNModel":
        self.train_smiles = list(smiles)
        self.train_targets = np.asarray(targets, dtype=np.float32)
        self.train_fingerprints = morgan_fingerprints(self.train_smiles)
        return self

    def predict_proba(self, smiles: list[str]) -> np.ndarray:
        output = []
        k = min(self.neighbors, len(self.train_smiles))
        for fingerprint in morgan_fingerprints(smiles):
            similarities = np.asarray(
                DataStructs.BulkTanimotoSimilarity(
                    fingerprint, self.train_fingerprints
                ),
                dtype=np.float32,
            )
            nearest = np.argpartition(similarities, -k)[-k:]
            weights = similarities[nearest]
            if weights.sum() == 0:
                output.append(self.train_targets.mean(axis=0))
            else:
                output.append(
                    np.average(self.train_targets[nearest], axis=0, weights=weights)
                )
        return np.asarray(output, dtype=np.float32)


class FingerprintLogisticModel:
    def __init__(self, class_weight: str | None = None):
        self.class_weight = class_weight
        self.classifier = OneVsRestClassifier(
            LogisticRegression(
                solver="liblinear",
                max_iter=500,
                class_weight=class_weight,
                random_state=42,
            ),
            # Process-based joblib workers can fail to deserialize the shared
            # fingerprint matrix on Python 3.14; sequential heads are reliable.
            n_jobs=1,
        )

    def fit(self, smiles: list[str], targets: np.ndarray) -> "FingerprintLogisticModel":
        self.classifier.fit(fingerprint_matrix(smiles), targets)
        return self

    def predict_proba(self, smiles: list[str]) -> np.ndarray:
        return np.asarray(
            self.classifier.predict_proba(fingerprint_matrix(smiles)),
            dtype=np.float32,
        )


class _MultilabelMLP(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, output_dim),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.layers(features)


class FingerprintDescriptorMLP:
    def __init__(
        self,
        hidden_dim: int = 256,
        dropout: float = 0.2,
        epochs: int = 80,
        batch_size: int = 128,
        learning_rate: float = 1e-3,
        seed: int = 42,
        positive_weighting: bool = False,
    ):
        self.hidden_dim = hidden_dim
        self.dropout = dropout
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.seed = seed
        self.positive_weighting = positive_weighting

    def _features(self, smiles: list[str], fit: bool = False) -> np.ndarray:
        fingerprint = fingerprint_matrix(smiles)
        descriptors = global_descriptors(smiles)
        if fit:
            self.descriptor_mean = descriptors.mean(axis=0)
            self.descriptor_scale = descriptors.std(axis=0)
            self.descriptor_scale[self.descriptor_scale < 1e-6] = 1.0
        descriptors = (descriptors - self.descriptor_mean) / self.descriptor_scale
        return np.concatenate([fingerprint, descriptors], axis=1).astype(np.float32)

    def fit(
        self,
        smiles: list[str],
        targets: np.ndarray,
        validation_smiles: list[str] | None = None,
        validation_targets: np.ndarray | None = None,
    ) -> "FingerprintDescriptorMLP":
        torch.manual_seed(self.seed)
        features = self._features(smiles, fit=True)
        targets = np.asarray(targets, dtype=np.float32)
        self.model = _MultilabelMLP(
            features.shape[1], targets.shape[1], self.hidden_dim, self.dropout
        )
        optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=self.learning_rate, weight_decay=1e-4
        )
        if self.positive_weighting:
            positives = targets.sum(axis=0)
            pos_weight = np.clip((len(targets) - positives) / np.maximum(positives, 1), 1, 20)
            loss_function = nn.BCEWithLogitsLoss(
                pos_weight=torch.as_tensor(pos_weight, dtype=torch.float32)
            )
        else:
            loss_function = nn.BCEWithLogitsLoss()

        loader = DataLoader(
            TensorDataset(torch.from_numpy(features), torch.from_numpy(targets)),
            batch_size=self.batch_size,
            shuffle=True,
        )
        validation_features = (
            torch.from_numpy(self._features(validation_smiles))
            if validation_smiles is not None
            else None
        )
        validation_tensor = (
            torch.as_tensor(validation_targets, dtype=torch.float32)
            if validation_targets is not None
            else None
        )
        best_loss = float("inf")
        best_state = None
        patience = 10
        stale_epochs = 0
        for _ in range(self.epochs):
            self.model.train()
            for batch_features, batch_targets in loader:
                optimizer.zero_grad()
                loss = loss_function(self.model(batch_features), batch_targets)
                loss.backward()
                optimizer.step()

            if validation_features is None:
                continue
            self.model.eval()
            with torch.no_grad():
                validation_loss = float(
                    loss_function(self.model(validation_features), validation_tensor)
                )
            if validation_loss < best_loss - 1e-5:
                best_loss = validation_loss
                best_state = {
                    key: value.detach().clone()
                    for key, value in self.model.state_dict().items()
                }
                stale_epochs = 0
            else:
                stale_epochs += 1
                if stale_epochs >= patience:
                    break
        if best_state is not None:
            self.model.load_state_dict(best_state)
        return self

    def predict_proba(self, smiles: list[str]) -> np.ndarray:
        self.model.eval()
        with torch.no_grad():
            logits = self.model(torch.from_numpy(self._features(smiles)))
        return torch.sigmoid(logits).numpy()


@dataclass
class ModelArtifact:
    model_name: str
    target_names: tuple[str, ...]
    model: object
    thresholds: np.ndarray | None = None
    training_smiles: tuple[str, ...] = ()

    def save(self, path: str | Path) -> None:
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: str | Path) -> "ModelArtifact":
        artifact = joblib.load(path)
        if not isinstance(artifact, cls):
            raise TypeError("Artifact is not an odor_prediction ModelArtifact")
        return artifact
