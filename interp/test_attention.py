import numpy as np
import torch

from attention import kinds, mass_by_kind, probs, rollout, to_grid

def test_grid_round_trip():
    ranges = kinds(141)
    row = np.arange(141, dtype=np.float32)
    grid = to_grid(row, 1, ranges)
    assert grid.shape == (8, 8) and grid[5, 2] == 64 + 42 and grid.ravel().tolist() == row[64:128].tolist()

def test_probs_matches_masked_softmax():
    q, k = torch.randn(1, 7, 15, 64), torch.randn(1, 9, 5, 64)
    mask = torch.rand(1, 7, 9) > 0.3
    p = probs(mask, q, k, 3, 64)
    full = (q.transpose(1, 2) @ k.repeat_interleave(3, 2).transpose(1, 2).transpose(2, 3)) / 8
    expected = full.masked_fill(~mask[:, None], float("-inf")).softmax(-1)
    assert p.shape == (1, 15, 7, 9) and torch.allclose(p, expected, atol=1e-6)

def test_mass_sums_to_one_and_rollout_rows():
    ranges = kinds(141)
    row = np.random.default_rng(0).dirichlet(np.ones(141))
    assert abs(sum(mass_by_kind(row, ranges).values()) - 1) < 1e-6
    prefix = np.random.default_rng(1).dirichlet(np.ones(6), size=(4, 15, 6))
    assert np.allclose(rollout(prefix).sum(-1), 1)
