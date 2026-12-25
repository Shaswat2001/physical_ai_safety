import numpy as np
import torch

from attribution import agreement, occlusion, pool

def test_ig_completeness_on_tanh():
    f, x, x0, m = lambda v: torch.tanh(3 * v), torch.tensor(2.0), torch.tensor(0.0), 32
    grads = []
    for k in range(1, m + 1):
        v = (x0 + (k - 0.5) / m * (x - x0)).requires_grad_()
        f(v).backward(); grads.append(v.grad.item())
    ig = (x - x0).item() * np.mean(grads)
    assert abs(ig - (f(x) - f(x0)).item()) < 0.01

def test_pool_recovers_cells():
    map224 = np.kron(np.arange(64).reshape(8, 8), np.ones((28, 28)))
    assert np.array_equal(pool(map224), np.arange(64).reshape(8, 8))
    assert abs(agreement(np.arange(64), np.arange(64) * 3) - 1) < 1e-9

def test_occlusion_is_model_agnostic():
    class Fake:
        initialize = None
        def predict_chunk(self, obs):  # action depends on the brightness of cell (2, 5) of the first camera only
            return np.full((50, 7), obs["observation.images.image"][56:84, 140:168].mean())
    obs = {"observation.images.image": np.full((224, 224, 3), 200, np.uint8), "observation.images.image2": np.zeros((224, 224, 3), np.uint8)}
    mean, std = occlusion(Fake(), obs, lambda c: c[0, 6], np.zeros((50, 32), np.float32), k_noise=2, fill="black")
    assert np.unravel_index(np.abs(mean[0]).argmax(), mean[0].shape) == (2, 5) and np.abs(mean[1]).max() == 0 and std.max() == 0
