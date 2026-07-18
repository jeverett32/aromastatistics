from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import Crippen, Descriptors, Lipinski, rdFingerprintGenerator

from odor_prediction.data import MoleculeDataset, molecule_identity_keys

FINGERPRINT_BITS = 2048
MORGAN_RADIUS = 2
GLOBAL_DESCRIPTOR_NAMES = (
    "molecular_weight",
    "logp",
    "tpsa",
    "h_donors",
    "h_acceptors",
    "rotatable_bonds",
    "ring_count",
    "fraction_csp3",
    "heavy_atoms",
    "formal_charge",
)


class UnionFind:
    def __init__(self, size: int):
        self.parent = list(range(size))

    def find(self, item: int) -> int:
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def union(self, left: int, right: int) -> None:
        left_root, right_root = self.find(left), self.find(right)
        if left_root != right_root:
            self.parent[right_root] = left_root


def molecules_from_smiles(smiles: list[str]) -> list[Chem.Mol]:
    molecules = [Chem.MolFromSmiles(value) for value in smiles]
    if any(mol is None for mol in molecules):
        raise ValueError("All SMILES must be valid before featurization")
    return molecules


def morgan_fingerprints(smiles: list[str]):
    generator = rdFingerprintGenerator.GetMorganGenerator(
        radius=MORGAN_RADIUS, fpSize=FINGERPRINT_BITS
    )
    return [generator.GetFingerprint(mol) for mol in molecules_from_smiles(smiles)]


def fingerprint_matrix(smiles: list[str]) -> np.ndarray:
    matrix = np.zeros((len(smiles), FINGERPRINT_BITS), dtype=np.float32)
    for row, fingerprint in enumerate(morgan_fingerprints(smiles)):
        DataStructs.ConvertToNumpyArray(fingerprint, matrix[row])
    return matrix


def global_descriptors(smiles: list[str]) -> np.ndarray:
    rows = []
    for mol in molecules_from_smiles(smiles):
        rows.append(
            [
                Descriptors.MolWt(mol),
                Crippen.MolLogP(mol),
                Descriptors.TPSA(mol),
                Lipinski.NumHDonors(mol),
                Lipinski.NumHAcceptors(mol),
                Lipinski.NumRotatableBonds(mol),
                Lipinski.RingCount(mol),
                Lipinski.FractionCSP3(mol),
                Lipinski.HeavyAtomCount(mol),
                sum(atom.GetFormalCharge() for atom in mol.GetAtoms()),
            ]
        )
    return np.asarray(rows, dtype=np.float32)


def identity_groups(smiles: list[str]) -> np.ndarray:
    union_find = UnionFind(len(smiles))
    seen: dict[tuple[str, str], int] = {}
    for index, value in enumerate(smiles):
        for kind, key in molecule_identity_keys(value).items():
            lookup = (kind, key)
            if lookup in seen:
                union_find.union(index, seen[lookup])
            else:
                seen[lookup] = index
    roots = [union_find.find(index) for index in range(len(smiles))]
    root_to_group = {root: group for group, root in enumerate(sorted(set(roots)))}
    return np.asarray([root_to_group[root] for root in roots], dtype=np.int64)


def chemical_clusters(
    smiles: list[str],
    identity_group: np.ndarray,
    similarity_threshold: float = 0.60,
) -> np.ndarray:
    """Leader-cluster identity groups by representative Morgan similarity."""
    if not 0 < similarity_threshold < 1:
        raise ValueError("similarity_threshold must be between 0 and 1")
    fingerprints = morgan_fingerprints(smiles)
    members: dict[int, list[int]] = defaultdict(list)
    for index, group in enumerate(identity_group):
        members[int(group)].append(index)

    ordered_groups = sorted(members, key=lambda group: (-len(members[group]), group))
    leader_fingerprints = []
    group_to_cluster: dict[int, int] = {}
    for group in ordered_groups:
        representative = fingerprints[members[group][0]]
        if not leader_fingerprints:
            cluster = 0
            leader_fingerprints.append(representative)
        else:
            similarities = DataStructs.BulkTanimotoSimilarity(
                representative, leader_fingerprints
            )
            best = int(np.argmax(similarities))
            if similarities[best] >= similarity_threshold:
                cluster = best
            else:
                cluster = len(leader_fingerprints)
                leader_fingerprints.append(representative)
        group_to_cluster[group] = cluster
    return np.asarray(
        [group_to_cluster[int(group)] for group in identity_group], dtype=np.int64
    )


def _assign_grouped_splits(
    groups: np.ndarray,
    targets: np.ndarray,
    ratios: tuple[float, float, float],
    seed: int,
) -> np.ndarray:
    names = np.asarray(["train", "validation", "test"])
    ratios_array = np.asarray(ratios, dtype=np.float64)
    if not np.isclose(ratios_array.sum(), 1.0):
        raise ValueError("Split ratios must sum to one")

    rng = np.random.default_rng(seed)
    unique_groups = np.unique(groups)
    rng.shuffle(unique_groups)
    unique_groups = sorted(
        unique_groups,
        key=lambda group: (
            -int((groups == group).sum()),
            -float(targets[groups == group].sum()),
        ),
    )

    target_sizes = ratios_array * len(groups)
    target_labels = ratios_array[:, None] * targets.sum(axis=0)[None, :]
    current_sizes = np.zeros(3, dtype=np.float64)
    current_labels = np.zeros((3, targets.shape[1]), dtype=np.float64)
    group_assignment: dict[int, int] = {}

    def objective(sizes: np.ndarray, labels: np.ndarray) -> float:
        size_error = np.square((sizes - target_sizes) / np.sqrt(target_sizes + 1)).sum()
        label_error = np.square(
            (labels - target_labels) / np.sqrt(target_labels + 1)
        ).mean()
        return float(size_error + 0.5 * label_error)

    for group in unique_groups:
        mask = groups == group
        group_size = int(mask.sum())
        group_labels = targets[mask].sum(axis=0)
        scores = []
        for split in range(3):
            candidate_sizes = current_sizes.copy()
            candidate_labels = current_labels.copy()
            candidate_sizes[split] += group_size
            candidate_labels[split] += group_labels
            scores.append(objective(candidate_sizes, candidate_labels))
        selected = int(np.argmin(scores))
        group_assignment[int(group)] = selected
        current_sizes[selected] += group_size
        current_labels[selected] += group_labels

    return names[[group_assignment[int(group)] for group in groups]]


@dataclass(frozen=True)
class SplitResult:
    assignments: pd.DataFrame
    summary: dict[str, dict[str, int]]


def make_splits(
    dataset: MoleculeDataset,
    seed: int = 42,
    similarity_threshold: float = 0.60,
    ratios: tuple[float, float, float] = (0.70, 0.15, 0.15),
) -> SplitResult:
    identities = identity_groups(dataset.smiles)
    clusters = chemical_clusters(dataset.smiles, identities, similarity_threshold)
    cluster_split = _assign_grouped_splits(clusters, dataset.targets, ratios, seed)
    interpolation_split = _assign_grouped_splits(
        identities, dataset.targets, ratios, seed + 1
    )

    canonical = [molecule_identity_keys(value)["canonical"] for value in dataset.smiles]
    assignments = pd.DataFrame(
        {
            "row_id": dataset.frame["row_id"],
            "canonical_smiles": canonical,
            "identity_group": identities,
            "chemical_cluster": clusters,
            "cluster_split": cluster_split,
            "interpolation_split": interpolation_split,
        }
    )
    summary = {
        split_column: {
            split: int((assignments[split_column] == split).sum())
            for split in ("train", "validation", "test")
        }
        for split_column in ("cluster_split", "interpolation_split")
    }
    return SplitResult(assignments=assignments, summary=summary)


def maximum_train_similarity(
    query_smiles: list[str], train_smiles: list[str]
) -> np.ndarray:
    train_fingerprints = morgan_fingerprints(train_smiles)
    values = []
    for fingerprint in morgan_fingerprints(query_smiles):
        similarities = DataStructs.BulkTanimotoSimilarity(
            fingerprint, train_fingerprints
        )
        values.append(max(similarities, default=0.0))
    return np.asarray(values, dtype=np.float32)
