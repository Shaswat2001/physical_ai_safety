"""Module 2: attention weights of one predict (model.attention), projected on the camera images and summed by token kind."""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from record import load  # noqa: E402

def to_grid(row, camera, ranges):
    """The 64 entries of one camera from an attention row, as the 8×8 patch grid (token k → row k//8, col k%8)."""
    start, end = next((s, e) for s, e, kind in ranges if kind == f"cam{camera}")
    side = int(np.sqrt(end - start))
    return np.asarray(row[start:end], np.float32).reshape(side, side)

def overlay(image, grid, alpha=0.6, clip=99, top=None):
    """Camera image (H,W,3 uint8) with the grid upscaled over it (bilinear, clipped at the `clip` percentile so one sink cell
    cannot black out the rest, or at a given `top`); returns float RGB in [0,1]."""
    from matplotlib import cm
    from PIL import Image

    top = max(np.percentile(grid, clip), 1e-8) if top is None else top
    heat = np.asarray(Image.fromarray(np.clip(grid / top, 0, 1).astype(np.float32)).resize(image.shape[1::-1], Image.BILINEAR))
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
    n, steps, ranges = prefix.shape[-1], cross.shape[0], att["ranges"]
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
    att = model.attention(ds.observation(args.row), ds.predicts["noise"][args.row])
    print({name: getattr(array, "shape", array) for name, array in att.items()})
    mass = figures(att, ds.observation(args.row), args.out)
    for kind, values in mass.items():
        print(f"{kind:9s}", " ".join(f"{v:.2f}" for v in values))
    print("figures in", args.out)

if __name__ == "__main__":
    main()
