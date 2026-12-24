import numpy as np
import torch

from ellipsoids import clearance, tensor

class ACG:
    def __init__(self, robot, margin=0.015, discount=0.95, strengths=np.linspace(0, 1.5, 16), schedule=(0.1, 0.2, 0.4, 0.6, 0.8, 1, 1, 1, 1, 1), horizon=10):
        self.robot, self.margin, self.discount, self.strengths, self.schedule, self.horizon = robot, margin, discount, strengths, schedule, horizon
        self.obstacles, self.joints, self.gripper = [], None, None
        self.calls = self.corrections = 0

    def clearances(self, chunk):
        _, centers, rotations = self.robot.predict(self.joints, self.gripper, chunk)
        return clearance(centers, rotations, self.robot.axes, self.obstacles)

    def cost(self, chunk):
        distance = self.clearances(chunk)
        near = (distance < self.margin).double()
        risk = (((self.margin - distance) / self.margin).clamp_min(0) * near).sum(1) / near.sum(1).clamp_min(1)
        return (self.discount ** torch.arange(len(risk), dtype=torch.float64) * risk).sum()

    def __call__(self, real, scale, speed, time):
        self.calls += 1
        if not self.obstacles:
            return np.zeros((len(real), 3))
        # models call this inside their own inference_mode sampling loop, where autograd is off
        with torch.inference_mode(False), torch.enable_grad():
            real, scale = tensor(real).requires_grad_(), tensor(scale)
            cost = self.cost(real)
            if cost.item() == 0:
                return np.zeros((len(real), 3))
            gradient = torch.autograd.grad(cost, real)[0][:, :3] * scale[:, :3]
        step = min(round((1 - time) * len(self.schedule)), len(self.schedule) - 1)
        direction = gradient / gradient.norm().clamp_min(1e-12) * self.schedule[step] * speed
        candidates = []
        with torch.no_grad():
            for strength in self.strengths:
                chunk = real.detach().clone()
                chunk[:, :3] -= time * strength * direction * scale[:, :3]
                distance = self.clearances(chunk).amin(1)
                candidates.append((strength, distance.min().item(), distance[: self.horizon].min().item()))
                if candidates[-1][1] >= self.margin:
                    break
        safe = [candidate for candidate in candidates if candidate[1] >= self.margin]
        prefix = [candidate for candidate in candidates if candidate[2] >= self.margin]
        strength = safe[0][0] if safe else max(prefix, key=lambda c: c[1])[0] if prefix else max(candidates, key=lambda c: c[2])[0]
        self.corrections += strength > 0
        return (strength * direction).numpy()
