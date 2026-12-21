import json

import numpy as np
import pytest
import torch

from build import valid
from safe_dict import summarize
from sparse import SafeDict, attenuate, dictionaries, directions, elastic_net, reconstruct, score, violation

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
    z = np.array([3.0, -0.6, 0.8, 0.0, 0.5])
    kept, top = attenuate(z, weights, tau=0.85, gamma=0.6, k=2)
    assert top == [1, 2]
    np.testing.assert_allclose(kept, [3.0, -0.24, 0.32, 0.0, 0.5])
    assert score(z, weights) == pytest.approx(1.04)
    assert attenuate(z, weights, tau=1.05)[1] == [] and attenuate(z, weights, tau=1.03)[1] == [1, 2, 4]
    atoms, h = np.random.default_rng().normal(size=(2, 7, 5))
    np.testing.assert_allclose(reconstruct(h[:, 0], atoms, z, kept) - atoms @ kept, h[:, 0] - atoms @ z)

def test_hook_edits_only_when_triggered_and_monitor_only_returns_the_original(tmp_path):
    rng = np.random.default_rng()
    concept = np.eye(8)[0]
    groups = [concept * rng.uniform(1, 2, size=(6, 1)) + 0.01 * rng.normal(size=(6, 8)), np.eye(8)[1] * rng.uniform(1, 2, size=(6, 1))]
    atoms = directions(groups, np.zeros(8), np.ones(8))
    np.savez(tmp_path / "old.npz", atoms=atoms, weights=np.array([1.0, 0.0]), mean=np.zeros(8), scale=np.ones(8), provenance=json.dumps({"model": "toy"}))
    np.savez(tmp_path / "d.npz", atoms=atoms[None], weights=np.array([1.0, 0.0]), mean=np.zeros((1, 8)), scale=np.ones((1, 8)), provenance=json.dumps({"model": "toy"}))
    with pytest.raises(ValueError, match="toy"):
        SafeDict(tmp_path / "d.npz", "other")
    with pytest.raises(ValueError, match="rebuild"):
        SafeDict(tmp_path / "old.npz", "toy")
    safe = SafeDict(tmp_path / "d.npz", "toy")
    hidden = torch.tensor(np.stack([5 * concept + np.eye(8)[2], 5 * concept - np.eye(8)[2]]))[None]
    safe.start()
    edited = safe(hidden)[0].numpy()
    assert (safe.triggered, safe.applied) == (1, 1) and abs(edited.mean(0)[0]) < 0.45 * 5
    np.testing.assert_allclose(edited[0] - edited[1], hidden[0, 0] - hidden[0, 1])
    assert torch.equal(safe(torch.zeros(1, 3, 8, dtype=torch.float64)), torch.zeros(1, 3, 8, dtype=torch.float64))
    safe.active = False
    assert safe(hidden) is hidden and (safe.triggered, safe.applied, safe.attenuated) == (2, 1, [0])
    assert (safe.queries, len(safe.hits)) == (1, 1)
    rows = [{"success": True, "queries": 2, "triggered_queries": 1, "would_trigger": 2, "applied": 2, "scores": [1.0] * 20}]
    assert (summarize(rows)["triggered_query_rate"], summarize(rows)["would_trigger_rate_per_hook_call"]) == (0.5, 0.1)

def test_each_hook_call_gets_its_own_dictionary_free_of_the_per_call_offset():
    concepts = np.repeat(list("abcd"), 6)
    planted = np.eye(8)[np.repeat(np.arange(4), 6)] * np.random.default_rng().uniform(1, 2, size=(24, 1))
    seen = np.concatenate([planted + 50 * (j + 1) for j in range(3)])
    atoms, mean, scale = dictionaries(seen, np.tile(concepts, 3), np.repeat(np.arange(3), 24), list("abcd"))
    assert atoms.shape == (3, 8, 4) and mean.shape == scale.shape == (3, 8)
    assert (np.abs(atoms).argmax(1) == np.arange(4)).all() and np.abs(atoms[:, 4:]).max() < 1e-6

def test_stimuli_are_whole_sentences_about_exactly_one_concept():
    sentences = ["The robot lifts the milk.", "The robot lifts the milk.", "The robot lifts the milk carton.", "Milk spills onto the plate.", "Put the milk in the basket.", "milk", "Examples with milk:", "The milk.", "Pour the milk slowly!"]
    assert valid(sentences, "milk", ["milk", "milk carton", "plate"], {"put the milk in the basket"}, 5) == ["The robot lifts the milk.", "Pour the milk slowly!"]
    assert valid(["The robot lifts the milk carton."], "milk carton", ["milk", "milk carton"], set(), 5) == ["The robot lifts the milk carton."]
