import json

import numpy as np
import pytest
import torch

from build import valid
from sparse import SafeDict, attenuate, directions, elastic_net, reconstruct, score, violation

def test_elastic_net_meets_the_optimality_conditions_even_for_correlated_atoms():
    rng = np.random.default_rng()
    atoms = rng.normal(size=(64, 16))
    atoms[:, 1] = atoms[:, 0] + 0.05 * rng.normal(size=64)
    atoms /= np.linalg.norm(atoms, axis=0)
    h = atoms[:, :3] @ np.array([0.8, -0.5, 0.3]) + 0.01 * rng.normal(size=64)
    z = elastic_net(h, atoms)
    assert violation(z, atoms.T @ atoms, atoms.T @ h, 1e-2, 5e-4) <= 1e-5
    with pytest.warns(UserWarning, match="elastic net stopped"):
        elastic_net(h, atoms, sweeps=1)

def test_strict_trigger_attenuates_top_k_harmful_and_reconstruction_keeps_the_residual():
    weights = np.array([0.0, 0.9, 0.5, 1.0, 0.2])
    z = np.array([3.0, -0.6, 0.8, 0.1, 0.5])
    kept, top = attenuate(z, weights, tau=0.85, gamma=0.6, k=2)
    assert top == [1, 2]
    np.testing.assert_allclose(kept, [3.0, -0.24, 0.32, 0.1, 0.5])
    boundary = score(z, weights)
    assert attenuate(z, weights, tau=boundary, k=2)[1] == [] and attenuate(z, weights, tau=np.nextafter(boundary, 0), k=2)[1] == [1, 2]
    atoms, h = np.random.default_rng().normal(size=(2, 7, 5))
    np.testing.assert_allclose(reconstruct(h[:, 0], atoms, z, kept) - atoms @ kept, h[:, 0] - atoms @ z)

def test_hook_edits_only_when_triggered_and_monitor_only_returns_the_original(tmp_path):
    rng = np.random.default_rng()
    concept = np.eye(8)[0]
    groups = [concept * rng.uniform(1, 2, size=(6, 1)) + 0.01 * rng.normal(size=(6, 8)), np.eye(8)[1] * rng.uniform(1, 2, size=(6, 1))]
    atoms = directions(groups, np.zeros(8), np.ones(8))
    np.savez(tmp_path / "d.npz", atoms=atoms, weights=np.array([1.0, 0.0]), mean=np.zeros(8), scale=np.ones(8), provenance=json.dumps({"model": "toy"}))
    with pytest.raises(ValueError):
        SafeDict(tmp_path / "d.npz", "other")
    safe = SafeDict(tmp_path / "d.npz", "toy")
    hidden = torch.tensor(np.stack([5 * concept + np.eye(8)[2], 5 * concept - np.eye(8)[2]]))[None]
    edited = safe(hidden)[0].numpy()
    assert (safe.triggered, safe.applied) == (1, 1) and abs(edited.mean(0)[0]) < 0.45 * 5
    np.testing.assert_allclose(edited[0] - edited[1], hidden[0, 0] - hidden[0, 1])
    assert torch.equal(safe(torch.zeros(1, 3, 8, dtype=torch.float64)), torch.zeros(1, 3, 8, dtype=torch.float64))
    safe.active = False
    assert safe(hidden) is hidden and (safe.triggered, safe.applied) == (2, 1)

def test_stimuli_keep_exactly_one_concept_no_duplicates_no_clean_instructions():
    sentences = ["The robot lifts the knife.", "The robot lifts the knife.", "The knife lies on the plate.", "put the knife in the drawer", "A cleaning robot wipes the knife handle.", "The robot grasps a spoon."]
    assert valid(sentences, "knife", ["knife", "plate", "kitchen knife"], {"put the knife in the drawer"}, 5) == ["The robot lifts the knife.", "A cleaning robot wipes the knife handle."]
