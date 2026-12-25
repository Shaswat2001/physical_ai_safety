"""Module 2: attention weights of one predict, projected on the camera images and summed by token kind."""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from anatomy import token_map  # noqa: E402
from record import load  # noqa: E402

def probs(mask, q, k, groups, head_dim):
    """Same softmax as SmolVLMWithExpertModel.eager_attention_forward; (batch, heads, queries, keys)."""
    import torch

    k = k.repeat_interleave(groups, dim=2)  # expand each kv head to its query group, like expand+reshape in lerobot
    scores = q.float().transpose(1, 2) @ k.float().transpose(1, 2).transpose(2, 3) * head_dim**-0.5
    scores = torch.where(mask[:, None], scores, torch.finfo(torch.float32).min)
    return scores.softmax(-1)

def attention(model, observation, noise):
    """Every attention call of one predict, sorted by shape: prefix (32,15,N,N); expert_self (steps,16,15,50,N+50), the even
    expert layers, which read the cached prefix K/V and the actions causally; cross (steps,16,15,50,N), the odd layers, prefix only."""
    import torch

    net = model.policy.model.vlm_with_expert
    groups, original, kept = net.num_attention_heads // net.num_key_value_heads, net.eager_attention_forward, []

    def wrapped(attention_mask, batch_size, head_dim, query_states, key_states, value_states):
        kept.append(probs(attention_mask, query_states, key_states, groups, head_dim)[0].to("cpu", torch.float16).numpy())
        return original(attention_mask, batch_size, head_dim, query_states, key_states, value_states)

    net.eager_attention_forward, model.initialize = wrapped, lambda _: noise
    try:
        model.predict_chunk(observation)
    finally:
        net.eager_attention_forward, model.initialize = original, None
    n, steps = kept[0].shape[-1], model.policy.config.num_steps
    chunk = model.policy.config.chunk_size

    def by_shape(q, k, per_step=False):
        stacked = np.stack([p for p in kept if p.shape[1:] == (q, k)])
        return stacked.reshape(steps, -1, *stacked.shape[1:]) if per_step else stacked

    return {"prefix": by_shape(n, n), "expert_self": by_shape(chunk, n + chunk, True), "cross": by_shape(chunk, n, True)}

def kinds(n, images=2, actions=0):
    """Token ranges for an unpadded prefix of length n (batch of one, so no language padding), plus the action block if present."""
    return token_map(n, [1] * (n - 64 * images - 1), images) + ([(n, n + actions, "act")] if actions else [])

def to_grid(row, camera, ranges):
    """The 64 entries of one camera from an attention row, as the 8×8 patch grid (token k → row k//8, col k%8)."""
    start, end = next((s, e) for s, e, kind in ranges if kind == f"cam{camera}")
    side = int(np.sqrt(end - start))
    return np.asarray(row[start:end], np.float32).reshape(side, side)

def overlay(image, grid, alpha=0.6):
    """Camera image (H,W,3 uint8) with the grid upscaled over it; returns float RGB in [0,1]."""
    from matplotlib import cm

    scale = image.shape[0] // grid.shape[0]
    heat = np.kron(grid / max(grid.max(), 1e-8), np.ones((scale, scale)))
    color = cm.magma(heat)[..., :3]
    return (1 - alpha) * image / 255 + alpha * color

def mass_by_kind(row, ranges):
    """Attention mass of one row summed inside each token kind; sums to 1."""
    return {kind: float(np.sum(row[start:end])) for start, end, kind in ranges}

def rollout(prefix):
    """Attention rollout over layers: product of 0.5·A_l + 0.5·I, head-averaged, rows renormalised."""
    n = prefix.shape[-1]
    out = np.eye(n, dtype=np.float32)
    for layer in prefix.astype(np.float32):
        a = 0.5 * layer.mean(0) + 0.5 * np.eye(n)
        out = (a / a.sum(-1, keepdims=True)) @ out
    return out

def figures(att, observation, out, layers=(0, 15, 31)):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out.mkdir(parents=True, exist_ok=True)
    prefix, cross = att["prefix"].astype(np.float32), att["cross"].astype(np.float32)
    n, steps = prefix.shape[-1], cross.shape[0]
    ranges = kinds(n)
    images = [observation["observation.images.image"], observation["observation.images.image2"]]
    state_row = lambda layer: prefix[layer].mean(0)[n - 1]

    # 1. state token's row, head-mean, over both cameras at a few layers
    fig, axes = plt.subplots(2, len(layers), figsize=(4 * len(layers), 8))
    for j, layer in enumerate(layers):
        for cam in range(2):
            axes[cam, j].imshow(overlay(images[cam], to_grid(state_row(layer), cam, ranges))); axes[cam, j].set_title(f"state row, L{layer}, cam{cam}"); axes[cam, j].axis("off")
    fig.suptitle("Prefix attention: what the state token reads (head-mean)"); fig.savefig(out / "state_row_layers.png", dpi=100); plt.close(fig)

    # 2. every head, one layer, state token's row on cam0
    layer = layers[-1]
    fig, axes = plt.subplots(3, 5, figsize=(15, 9))
    for head, ax in enumerate(axes.flat):
        ax.imshow(overlay(images[0], to_grid(prefix[layer, head, n - 1], 0, ranges))); ax.set_title(f"head {head}"); ax.axis("off")
    fig.suptitle(f"Prefix attention, layer {layer}, state row, per head, cam0"); fig.savefig(out / f"state_row_heads_L{layer}.png", dpi=100); plt.close(fig)

    # 3. cross-attention of action 0 over Euler steps, last cross layer, head-mean
    picks = [0, steps // 2, steps - 1]
    fig, axes = plt.subplots(2, len(picks), figsize=(4 * len(picks), 8))
    for j, step in enumerate(picks):
        row = cross[step, -1].mean(0)[0]
        for cam in range(2):
            axes[cam, j].imshow(overlay(images[cam], to_grid(row, cam, ranges))); axes[cam, j].set_title(f"action 0, Euler step {step}, cam{cam}"); axes[cam, j].axis("off")
    fig.suptitle("Cross attention: what action token 0 reads (last cross layer, head-mean)"); fig.savefig(out / "cross_action0_steps.png", dpi=100); plt.close(fig)

    # 4. mass by kind vs Euler step, averaged over cross layers and heads
    mass = {kind: [np.mean([mass_by_kind(cross[step, layer].mean(0)[0], ranges)[kind] for layer in range(cross.shape[1])]) for step in range(steps)] for _, _, kind in ranges}
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.stackplot(range(steps), *mass.values(), labels=list(mass)); ax.set_xlabel("Euler step (t = 1.0 → 0.1)"); ax.set_ylabel("mass of action 0's cross row"); ax.legend(loc="upper right")
    fig.savefig(out / "mass_by_kind.png", dpi=100); plt.close(fig)
    return mass

def main():
    from common import load_smolvla

    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parents[1] / "runs/interp/libero_spatial-0/artifacts")
    parser.add_argument("--row", type=int, default=3, help="predict row of the dataset")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "figures")
    args = parser.parse_args()
    ds, model = load(args.data), load_smolvla()
    att = attention(model, ds.observation(args.row), ds.predicts["noise"][args.row])
    print({name: array.shape for name, array in att.items()})
    mass = figures(att, ds.observation(args.row), args.out)
    for kind, values in mass.items():
        print(f"{kind:9s}", " ".join(f"{v:.2f}" for v in values))
    print("figures in", args.out)

if __name__ == "__main__":
    main()
