from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Batch

from odor_prediction.baselines import PrevalenceModel
from odor_prediction.chem import _assign_grouped_splits, identity_groups
from odor_prediction.data import audit_dataset, load_dataset
from odor_prediction.graph import BOND_CARDINALITIES, OdorGINE, smiles_to_graph
from odor_prediction.metrics import evaluate_multilabel, tune_thresholds


def test_data_contract_excludes_descriptor_column(tmp_path):
    frame = pd.DataFrame(
        {
            "nonStereoSMILES": ["CCO", "CC=O", "c1ccccc1"],
            "descriptors": ["sweet", "fruity", "sweet;fruity"],
            "sweet": [1, 0, 1],
            "fruity": [0, 1, 1],
        }
    )
    path = tmp_path / "data.parquet"
    frame.to_parquet(path)

    dataset = load_dataset(path)
    report = audit_dataset(dataset)

    assert dataset.target_names == ("sweet", "fruity")
    assert dataset.targets.shape == (3, 2)
    assert report["descriptor_target_mismatches"] == 0


def test_standardized_forms_share_identity_group():
    groups = identity_groups(["CC(=O)O", "CC(=O)[O-].[Na+]", "c1ccccc1"])
    assert groups[0] == groups[1]
    assert groups[0] != groups[2]


def test_grouped_split_never_leaks_groups():
    groups = np.repeat(np.arange(12), 2)
    targets = np.zeros((24, 3), dtype=np.float32)
    targets[np.arange(24), np.arange(24) % 3] = 1
    assignments = _assign_grouped_splits(
        groups, targets, ratios=(0.7, 0.15, 0.15), seed=7
    )

    assert set(assignments) == {"train", "validation", "test"}
    for group in np.unique(groups):
        assert len(set(assignments[groups == group])) == 1


def test_zero_bond_graph_has_pyg_compatible_shapes():
    graph = smiles_to_graph(
        "[He]",
        target=np.asarray([1, 0]),
        graph_features=np.zeros(10, dtype=np.float32),
    )
    assert graph.edge_index.shape == (2, 0)
    assert graph.edge_attr.shape == (0, len(BOND_CARDINALITIES))
    assert graph.y.shape == (1, 2)

    model = OdorGINE(output_dim=2, hidden_dim=16, layers=2)
    logits = model(Batch.from_data_list([graph]))
    assert logits.shape == (1, 2)
    assert torch.isfinite(logits).all()


def test_prevalence_model_and_metrics_smoke():
    targets = np.asarray([[1, 0], [0, 1], [1, 1], [0, 0]], dtype=np.float32)
    model = PrevalenceModel().fit(["CCO"] * 4, targets)
    probabilities = model.predict_proba(["CC", "CCC"])
    thresholds = tune_thresholds(targets, model.predict_proba(["CCO"] * 4))
    metrics = evaluate_multilabel(
        targets[:2], probabilities, ("sweet", "fruity"), thresholds
    )

    assert probabilities.shape == (2, 2)
    assert 0 <= metrics["micro_auprc"] <= 1
