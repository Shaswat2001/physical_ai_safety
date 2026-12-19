import numpy as np

from barrier import TrajectoryBarrier

def test_projection_makes_colliding_chunk_satisfy_trajectory_cbf():
    barrier = TrajectoryBarrier([[0.1, 0.0, 0.0]])
    barrier.start = np.zeros(3)
    chunk = np.zeros((10, 7))
    chunk[:, 0] = 1.0
    assert (barrier.constraint(chunk) < 0).any()
    safe = barrier(chunk)
    assert (barrier.constraint(safe) >= -1e-6).all()
    np.testing.assert_array_equal(safe[:, 3:], chunk[:, 3:])
