import numpy as np

from train import gae

def test_advantages_stop_at_episode_boundaries():
    advantages = gae([0.0, 1.0, 0.0, 2.0], [0.5, 0.5, 1.0, 1.0], [False, True, False, True], gamma=0.9, lam=0.5)
    first = 0.0 + 0.9 * 0.5 - 0.5 + 0.9 * 0.5 * 0.5
    np.testing.assert_allclose(advantages, [first, 0.5, 0.0 + 0.9 * 1.0 - 1.0 + 0.45 * 1.0, 1.0])

def test_update_follows_the_lagrangian_objective_and_its_cost_sign():
    import torch
    from types import SimpleNamespace
    from train import update

    def moved(lagrange):
        theta = torch.zeros((), requires_grad=True)
        agent = SimpleNamespace(evaluate=lambda observation, noise, sample: (theta, {"reward": torch.zeros(()), "cost": torch.zeros(())}))
        decision = {"observation": None, "noise": None, "sample": None, "logp": torch.zeros(()), "reward": 0.0, "cost": 0.0, "reward_sum": 1.0, "cost_sum": 3.0, "done": True}
        update(agent, [decision], lagrange, [torch.optim.SGD([theta], lr=1.0)], repeats=1, max_norm=100.0)
        return theta.item()

    assert np.isclose(moved(0.0), 1.0) and np.isclose(moved(1.0), (1.0 - 3.0) / 2)
