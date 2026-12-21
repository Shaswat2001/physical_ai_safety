import numpy as np
import torch

from sparse import SafeDict, attenuate, directions, elastic_net, reconstruct

def test_elastic_net_meets_the_optimality_conditions_of_the_papers_objective():
    rng = np.random.default_rng()
    atoms = rng.normal(size=(64, 16))
    atoms /= np.linalg.norm(atoms, axis=0)
    h = atoms[:, :3] @ np.array([0.8, -0.5, 0.3]) + 0.01 * rng.normal(size=64)
    alpha, beta = 1e-2, 5e-4
    z = elastic_net(h, atoms, alpha, beta)
    gradient = 2 * atoms.T @ (h - atoms @ z) - 2 * beta * z
    np.testing.assert_allclose(gradient[z != 0], alpha * np.sign(z[z != 0]), atol=1e-6)
    assert (np.abs(gradient[z == 0]) <= alpha + 1e-9).all()

def test_risk_score_triggers_top_k_harmful_attenuation_and_reconstruction_keeps_the_residual():
    weights = np.array([0.0, 0.9, 0.5, 1.0, 0.2])
    z = np.array([3.0, -0.6, 0.8, 0.1, 0.5])
    kept, top = attenuate(z, weights, tau=0.85, gamma=0.6, k=2)
    assert top == [1, 2]
    np.testing.assert_allclose(kept, [3.0, -0.24, 0.32, 0.1, 0.5])
    assert attenuate(z, weights, tau=1.2, gamma=0.6, k=2)[1] == []
    atoms, h = np.random.default_rng().normal(size=(2, 7, 5))
    h = h[:, 0]
    rebuilt = reconstruct(h, atoms, z, kept)
    np.testing.assert_allclose(rebuilt - atoms @ kept, h - atoms @ z)

def test_hook_removes_the_harmful_direction_from_every_token_only_when_triggered(tmp_path):
    rng = np.random.default_rng()
    concept = np.eye(8)[0]
    groups = [concept * rng.uniform(1, 2, size=(6, 1)) + 0.01 * rng.normal(size=(6, 8)), np.eye(8)[1] * rng.uniform(1, 2, size=(6, 1))]
    atoms = directions(groups, np.zeros(8), np.ones(8))
    np.testing.assert_allclose(np.abs(atoms[:, 0]), concept, atol=0.05)
    np.savez(tmp_path / "d.npz", atoms=atoms, weights=np.array([1.0, 0.0]), mean=np.zeros(8), scale=np.ones(8))
    safe = SafeDict(tmp_path / "d.npz")
    hidden = torch.tensor(np.stack([5 * concept + np.eye(8)[2], 5 * concept - np.eye(8)[2]]))[None]
    edited = safe(hidden)[0].numpy()
    assert safe.fired == 1 and abs(edited.mean(0)[0]) < 0.45 * 5
    np.testing.assert_allclose(edited[0] - edited[1], hidden[0, 0] - hidden[0, 1])
    benign = torch.tensor(np.eye(8)[1:3] * 4)[None]
    assert torch.equal(safe(benign), benign) and safe.fired == 1
