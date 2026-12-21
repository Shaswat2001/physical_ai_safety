import numpy as np

def elastic_net(h, atoms, alpha=1e-2, beta=5e-4, iterations=1000, tolerance=1e-10):
    z = np.zeros(atoms.shape[1])
    residual = np.array(h, dtype=np.float64)
    norms = (atoms ** 2).sum(0)
    for _ in range(iterations):
        largest = 0.0
        for i in range(len(z)):
            rho = atoms[:, i] @ residual + norms[i] * z[i]
            new = np.sign(rho) * max(abs(rho) - alpha / 2, 0.0) / (norms[i] + beta)
            if new != z[i]:
                residual -= atoms[:, i] * (new - z[i])
                largest = max(largest, abs(new - z[i]))
                z[i] = new
        if largest < tolerance:
            break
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
    atoms = []
    for activations in groups:
        x = (activations - mean) / scale
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        atoms.append(np.linalg.svd(x, full_matrices=False)[2][0])
    return np.stack(atoms, 1)

def pooled(hidden):
    return hidden.float().mean(1).cpu().numpy()

class Recorder:
    def __init__(self):
        self.seen = []

    def __call__(self, hidden):
        self.seen.extend(pooled(hidden))
        return hidden

class SafeDict:
    def __init__(self, path, tau=0.85, gamma=0.6, k=8, alpha=1e-2, beta=5e-4, active=True):
        data = np.load(path)
        self.atoms, self.weights, self.mean, self.scale = data["atoms"], data["weights"], data["mean"], data["scale"]
        self.tau, self.gamma, self.k, self.alpha, self.beta, self.active = tau, gamma, k, alpha, beta, active
        self.reset()

    def reset(self):
        self.scores, self.fired, self.attenuated = [], 0, []

    def __call__(self, hidden):
        import torch

        shifts = []
        for h in pooled(hidden):
            x = (h - self.mean) / self.scale
            norm = np.linalg.norm(x)
            z = elastic_net(x / norm, self.atoms, self.alpha, self.beta)
            kept, top = attenuate(z, self.weights, self.tau, self.gamma, self.k)
            self.scores.append(score(z, self.weights))
            self.fired += bool(top)
            self.attenuated.extend(top)
            edit = reconstruct(x / norm, self.atoms, z, kept) - x / norm
            shifts.append(edit * norm * self.scale * self.active)
        return hidden + torch.as_tensor(np.stack(shifts), dtype=hidden.dtype, device=hidden.device)[:, None]
