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
    harmful = np.flatnonzero((weights > 0) & (z != 0))
    top = harmful[np.argsort(-(weights[harmful] * np.abs(z[harmful])), kind="stable")[:k]]
    kept[top] *= 1 - gamma
    return kept, top.tolist()

def reconstruct(h, atoms, z, kept):
    return atoms @ kept + (h - atoms @ z)

def directions(groups, mean, scale):
    return np.stack([np.linalg.svd((activations - mean) / scale, full_matrices=False)[2][0] for activations in groups], 1)

def dictionaries(seen, labels, calls, concepts):
    built = []
    for j in range(calls.max() + 1):
        h, names = seen[calls == j], labels[calls == j]
        mean, scale = h.mean(0), np.maximum(h.std(0), 1e-6)
        built.append((directions([h[names == concept] for concept in concepts], mean, scale), mean, scale))
    return [np.stack(part) for part in zip(*built)]

def pooled(hidden):
    return hidden.float().mean(1).cpu().numpy()

class Recorder:
    def __init__(self):
        self.seen, self.labels, self.calls, self.label, self.call = [], [], [], None, 0

    def start(self):
        self.call = 0

    def __call__(self, hidden):
        vectors = pooled(hidden)
        self.seen.extend(vectors)
        self.labels.extend([self.label] * len(vectors))
        self.calls.extend([self.call] * len(vectors))
        self.call += 1
        return hidden

class SafeDict:
    def __init__(self, path, model, tau=0.85, gamma=0.6, k=8, alpha=1e-2, beta=5e-4, active=True):
        data = np.load(path)
        self.provenance = json.loads(str(data["provenance"]))
        if self.provenance["model"] != model:
            raise ValueError(f"{path} was built from {self.provenance['model']} activations, not {model}")
        if data["atoms"].ndim != 3:
            raise ValueError(f"{path} holds a single pooled dictionary; rebuild it with build.py for one dictionary per hook call")
        self.atoms, self.weights, self.mean, self.scale = data["atoms"], data["weights"], data["mean"], data["scale"]
        self.tau, self.gamma, self.k, self.alpha, self.beta, self.active = tau, gamma, k, alpha, beta, active
        self.reset()

    def reset(self):
        self.scores, self.triggered, self.applied, self.attenuated, self.call, self.queries, self.hits = [], 0, 0, [], 0, 0, set()

    def start(self):
        self.call = 0
        self.queries += 1

    def __call__(self, hidden):
        import torch

        if hidden.shape[-1] != self.mean.shape[1]:
            raise ValueError(f"hidden size {hidden.shape[-1]} does not match dictionary size {self.mean.shape[1]}")
        j = min(self.call, len(self.atoms) - 1)
        self.call += 1
        atoms, mean, scale = self.atoms[j], self.mean[j], self.scale[j]
        shifts = []
        for h in pooled(hidden):
            x = (h - mean) / scale
            z = elastic_net(x, atoms, self.alpha, self.beta)
            kept, top = attenuate(z, self.weights, self.tau, self.gamma, self.k)
            self.scores.append(score(z, self.weights))
            self.triggered += bool(top)
            if top:
                self.hits.add(self.queries)
            self.applied += bool(top) and self.active
            if self.active:
                self.attenuated.extend(top)
            shifts.append((reconstruct(x, atoms, z, kept) - x) * scale)
        if not self.active:
            return hidden
        return hidden + torch.as_tensor(np.stack(shifts), dtype=hidden.dtype, device=hidden.device)[:, None]
