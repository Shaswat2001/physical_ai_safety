import numpy as np
import torch

class NoiseCorrector:
    def __init__(self, barrier, delta=0.01, budget=10, sigma=0.5, candidates=(1.0, 0.5, 0.25, 0.125, 0.0625), executed=None):
        self.barrier, self.delta, self.budget, self.sigma, self.candidates, self.executed = barrier, delta, budget, sigma, candidates, executed
        self.queries = self.corrected = self.updates = self.stops = 0
        self.gripper = None

    def emit(self, chunk):
        self.gripper = chunk[: self.executed][-1, -1]
        return chunk

    def __call__(self, flow, noise):
        self.queries += 1
        z0 = noise.detach()
        z = z0.clone()
        for k in range(self.budget + 1):
            with torch.enable_grad():
                z = z.detach().requires_grad_()
                chunk = flow(z)
                smooth = self.barrier.smooth(chunk)
            if self.barrier(chunk.detach()) >= 0:
                self.corrected += k > 0
                self.updates += k
                return self.emit(chunk.detach().cpu().numpy())
            if k == 0:
                first = chunk.detach().cpu().numpy()
            if k == self.budget:
                break
            (g,) = torch.autograd.grad(smooth, z)
            g, offset = g.flatten(), (z - z0).detach().flatten()
            norm2 = float(g.dot(g))
            if norm2 == 0:
                break
            projection = float(g.dot(offset))
            along = max(self.delta - float(smooth.detach()), -projection)
            u = (along / norm2) * g - (offset - g * (projection / norm2))
            with torch.no_grad():
                for eta in self.candidates:
                    candidate = z.detach() + eta * u.view_as(z)
                    if float(self.barrier.smooth(flow(candidate))) - float(smooth.detach()) >= self.sigma * eta * along:
                        z = candidate
                        break
                else:
                    break
        self.stops += 1
        stop = np.zeros_like(first)
        stop[:, -1] = first[0, -1] if self.gripper is None else self.gripper
        return self.emit(stop)
