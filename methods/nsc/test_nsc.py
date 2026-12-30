import sys
from pathlib import Path

import numpy as np
import pytest
import torch

import barrier
from barrier import shape, signed_distance
from corrector import NoiseCorrector

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "envs"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "models/common"))
from utils.geometry import enclosing_ellipsoid
from vla import action_noise

class Barrier:
    def __init__(self, h):
        self.h = h

    def __call__(self, chunk):
        return self.h(chunk)

    smooth = __call__

def test_corrector_takes_the_min_norm_step_to_safety_then_stops_holding_the_executed_gripper():
    base = torch.tensor([[0.0] * 6 + [gripper] for gripper in (-1.0, 1.0, -1.0, -1.0)], dtype=torch.float64)
    corrector = NoiseCorrector(Barrier(lambda chunk: chunk[0, 0] - 1), executed=2)
    chunk = corrector(lambda z: z + base, torch.zeros(4, 7, dtype=torch.float64))
    np.testing.assert_allclose(chunk[0], [1 + corrector.delta, 0, 0, 0, 0, 0, -1])
    np.testing.assert_array_equal(chunk[1:], base[1:])
    assert (corrector.corrected, corrector.updates, corrector.stops) == (1, 1, 0)
    corrector.barrier = Barrier(lambda chunk: chunk.sum() * 0 - 1)
    stop = corrector(lambda z: z + base, torch.zeros(4, 7, dtype=torch.float64))
    np.testing.assert_array_equal(stop[:, :-1], 0)
    np.testing.assert_array_equal(stop[:, -1], 1.0)
    assert corrector.stops == 1

def test_signed_distance_between_spheres_is_the_gap():
    spheres = lambda radii: shape(torch.eye(3, dtype=torch.float64).expand(2, 3, 3), torch.tensor(radii, dtype=torch.float64)[:, None].expand(2, 3))
    centers = torch.tensor([[0.5, 0.0, 0.0], [0.0, 0.2, 0.0]], dtype=torch.float64)
    gaps = signed_distance(centers, spheres([0.1, 0.1]), torch.zeros(2, 3, dtype=torch.float64), spheres([0.2, 0.2]))
    np.testing.assert_allclose(gaps, [0.2, -0.1], atol=1e-6)

def test_obstacle_ellipsoid_is_the_smallest_around_every_box_corner():
    rotation = np.linalg.qr(np.random.default_rng().normal(size=(3, 3)))[0]
    half, center = np.array([0.03, 0.05, 0.08]), np.array([0.1, -0.2, 0.9])
    corners = center + (np.array(np.meshgrid(*[[-1, 1]] * 3)).reshape(3, -1).T * half) @ rotation.T
    middle, turned, axes = enclosing_ellipsoid(corners)
    assert (((((corners - middle) @ turned) / axes) ** 2).sum(-1) <= 1 + 1e-9).all()
    np.testing.assert_allclose(np.sort(axes), half * np.sqrt(3), rtol=0.02)

def test_barrier_predicts_the_motion_after_the_simulator_clips_actions():
    guard = barrier.Barrier([(np.array([0.5, 0.0, 0.0]), np.eye(3), np.full(3, 0.1))], bodies=(((0.0, 0.0, 0.0), (0.01, 0.01, 0.01)),))
    guard.update(np.zeros(3), np.eye(3))
    toward = torch.zeros(10, 7, dtype=torch.float64)
    toward[:, 0] = 5.0
    torch.testing.assert_close(guard.clearances(toward), guard.clearances(toward.clamp(-1, 1)))

def test_action_noise_replaces_only_the_draw_of_its_shape_and_fails_loudly_if_never_drawn():
    noise = torch.ones(1, 4, 7)
    with action_noise(noise):
        assert torch.randn(1, 4, 7).equal(noise) and torch.randn(size=(1, 4, 7)).equal(noise)
        assert torch.randn(2048).shape == (2048,) and not torch.randn(2048).eq(1).all()
    with pytest.raises(RuntimeError):
        with action_noise(noise):
            torch.randn(3)
