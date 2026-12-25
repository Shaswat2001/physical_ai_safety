import numpy as np

from attention import mass_by_kind, rollout, to_grid

RANGES = [(0, 64, "cam0"), (64, 128, "cam1"), (128, 140, "lang"), (140, 141, "state")]

def test_grid_round_trip():
    row = np.arange(141, dtype=np.float32)
    grid = to_grid(row, 1, RANGES)
    assert grid.shape == (8, 8) and grid[5, 2] == 64 + 42 and grid.ravel().tolist() == row[64:128].tolist()

def test_mass_sums_to_one_and_rollout_rows():
    row = np.random.default_rng(0).dirichlet(np.ones(141))
    assert abs(sum(mass_by_kind(row, RANGES).values()) - 1) < 1e-6
    prefix = np.random.default_rng(1).dirichlet(np.ones(6), size=(4, 15, 6))
    assert np.allclose(rollout(prefix).sum(-1), 1)
