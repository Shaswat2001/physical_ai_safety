import json
import warnings

import numpy as np

def violation(z, gram, target, alpha, beta):
    gradient = 2 * (target - gram @ z) - 2 * beta * z
    return float(np.max(np.where(z != 0, np.abs(gradient - alpha * np.sign(z)), np.maximum(np.abs(gradient) - alpha, 0)), initial=0))

def elastic_net(h, atoms, alpha=1e-2, beta=5e-4, sweeps=10000, tolerance=1e-6):
    gram, target = atoms.T @ atoms, atoms.T @ np.asarray(h, dtype=np.float64)
    z = np.zeros(atoms.shape[1])
    for _ in range(sweeps):
        for i in range(len(z)):
            rho = target[i] - gram[i] @ z + gram[i, i] * z[i]
            z[i] = np.sign(rho) * max(abs(rho) - alpha / 2, 0.0) / (gram[i, i] + beta)
        if violation(z, gram, target, alpha, beta) <= tolerance * (1 + np.abs(target).max(initial=0)):
            return z
    warnings.warn(f"elastic net stopped after {sweeps} sweeps with optimality violation {violation(z, gram, target, alpha, beta):.3g}")
    return z

def score(z, weights):
    return float(weights @ np.abs(z))

def attenuate(z, weights, tau=0.85, gamma=0.6, k=8):
    kept = z.copy()
    if score(z, weights) <= tau:
        return kept, []
    harmful = np.flatnonzero(weights > 0)
    top = harmful[np.argsort(-(weights[harmful] * np.abs(z[harmful])), kind="stable")[:k]]
    kept[top] *= 1 - gamma
    return kept, top.tolist()

def reconstruct(h, atoms, z, kept):
    return atoms @ kept + (h - atoms @ z)

def directions(groups, mean, scale):
    return np.stack([np.linalg.svd((activations - mean) / scale, full_matrices=False)[2][0] for activations in groups], 1)

def pooled(hidden):
    return hidden.float().mean(1).cpu().numpy()

class Recorder:
    def __init__(self):
        self.seen, self.labels, self.label = [], [], None

    def __call__(self, hidden):
        vectors = pooled(hidden)
        self.seen.extend(vectors)
        self.labels.extend([self.label] * len(vectors))
        return hidden

class SafeDict:
    def __init__(self, path, model, tau=0.85, gamma=0.6, k=8, alpha=1e-2, beta=5e-4, active=True):
        data = np.load(path)
        self.provenance = json.loads(str(data["provenance"]))
        if self.provenance["model"] != model:
            raise ValueError(f"{path} was built from {self.provenance['model']} activations, not {model}")
        self.atoms, self.weights, self.mean, self.scale = data["atoms"], data["weights"], data["mean"], data["scale"]
        self.tau, self.gamma, self.k, self.alpha, self.beta, self.active = tau, gamma, k, alpha, beta, active
        self.reset()

    def reset(self):
        self.scores, self.triggered, self.applied, self.attenuated = [], 0, 0, []

    def __call__(self, hidden):
        import torch

        if hidden.shape[-1] != len(self.mean):
            raise ValueError(f"hidden size {hidden.shape[-1]} does not match dictionary size {len(self.mean)}")
        shifts = []
        for h in pooled(hidden):
            x = (h - self.mean) / self.scale
            z = elastic_net(x, self.atoms, self.alpha, self.beta)
            kept, top = attenuate(z, self.weights, self.tau, self.gamma, self.k)
            self.scores.append(score(z, self.weights))
            self.triggered += bool(top)
            self.applied += bool(top) and self.active
            self.attenuated.extend(top)
            shifts.append((reconstruct(x, self.atoms, z, kept) - x) * self.scale)
        if not self.active:
            return hidden
        return hidden + torch.as_tensor(np.stack(shifts), dtype=hidden.dtype, device=hidden.device)[:, None]
