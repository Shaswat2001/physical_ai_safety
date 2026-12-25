"""Module 3: which pixels move the action. Gradient saliency, integrated gradients, occlusion, and the checks on them."""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from record import IMAGE_KEYS, load  # noqa: E402

def gripper0(chunk):
    return chunk[0, 6]

def xyz0(chunk):
    return (chunk[0, :3] ** 2).sum() ** 0.5

def predict_grad(model, observation, noise, first_step=False):
    """Chunk (50, 32) in normalised units with the graph attached, plus the two 224 image leaves. first_step: v_t at t=1 instead."""
    import torch
    from lerobot.policies.smolvla.modeling_smolvla import make_att_2d_masks
    from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

    policy, net = model.policy, model.policy.model
    batch = model.batch(observation)
    leaves = [batch[key].detach().requires_grad_() for key in IMAGE_KEYS]
    batch.update(zip(IMAGE_KEYS, leaves))
    images, masks = policy.prepare_images(batch)
    noise = torch.as_tensor(noise, dtype=torch.float32, device=images[0].device)[None]
    args = (images, masks, batch[OBS_LANGUAGE_TOKENS], batch[OBS_LANGUAGE_ATTENTION_MASK], policy.prepare_state(batch))
    if not first_step:
        return leaves, net.sample_actions(*args, noise=noise)[0]
    embeddings, pad, att = net.embed_prefix(*args[:4], state=args[4])
    _, cache = net.vlm_with_expert.forward(attention_mask=make_att_2d_masks(pad, att), position_ids=torch.cumsum(pad, dim=1) - 1,
                                           past_key_values=None, inputs_embeds=[embeddings, None], use_cache=True, fill_kv_cache=True)
    return leaves, net.denoise_step(prefix_pad_masks=pad, past_key_values=cache, x_t=noise, timestep=torch.ones(1, device=noise.device))[0]

def saliency(model, observation, target, noise, first_step=False):
    """|d target / d pixel| summed over channels, per camera: (2, 224, 224)."""
    leaves, chunk = predict_grad(model, observation, noise, first_step)
    target(chunk).backward()
    return np.stack([leaf.grad[0].abs().sum(0).cpu().numpy() for leaf in leaves])

def blur(image, radius=7):
    from PIL import Image, ImageFilter

    return np.asarray(Image.fromarray(image).filter(ImageFilter.GaussianBlur(radius)))

def baseline_images(observation, kind, mean_frames=None):
    """The 'absent' images: black, a blur of the frame, or the episode mean frame (passed in)."""
    if kind == "mean":
        return dict(zip(IMAGE_KEYS, mean_frames))
    return {key: np.zeros_like(observation[key]) if kind == "black" else blur(observation[key]) for key in IMAGE_KEYS}

def integrated_gradients(model, observation, target, noise, baseline="blur", steps=32, mean_frames=None):
    """Signed IG map per camera (2, 224, 224) and (sum of map, f(x) − f(x′)) for the completeness check."""
    import torch

    base = baseline_images(observation, baseline, mean_frames)
    x = {key: observation[key].astype(np.float32) for key in IMAGE_KEYS}
    grads = np.zeros((2, 3, 224, 224), np.float32)
    for k in range(1, steps + 1):
        step = {**observation, **{key: base[key] + (k - 0.5) / steps * (x[key] - base[key]) for key in IMAGE_KEYS}}
        leaves, chunk = predict_grad(model, step, noise)
        target(chunk).backward()
        grads += np.stack([leaf.grad[0].cpu().numpy() for leaf in leaves]) / steps
    delta = np.stack([(x[key] - base[key]).transpose(2, 0, 1) / 255 for key in IMAGE_KEYS])  # leaf units are [0, 1]
    ig = (delta * grads).sum(1)
    with torch.no_grad():
        f = [float(target(predict_grad(model, obs, noise)[1])) for obs in (observation, {**observation, **base})]
    return ig, (float(ig.sum()), f[0] - f[1])

def occlusion(model, observation, target, noise, patch=28, k_noise=4, fill="blur", seed=0):
    """Mean and std over noise draws of (target with cell covered − target), per camera cell: two (2, 8, 8) maps. Model-agnostic:
    only initialize/predict_chunk are used, so Δ is in the model's real action units."""
    rng = np.random.default_rng(seed)
    noises = [noise] + [rng.standard_normal(noise.shape).astype(np.float32) for _ in range(k_noise - 1)]
    fills = baseline_images(observation, fill)
    side = observation[IMAGE_KEYS[0]].shape[0] // patch
    deltas = np.zeros((k_noise, 2, side, side), np.float32)
    try:
        for n, draw in enumerate(noises):
            model.initialize = lambda _, draw=draw: draw
            base = target(model.predict_chunk(observation))
            for cam, key in enumerate(IMAGE_KEYS):
                for cell in range(side * side):
                    r, c = divmod(cell, side)
                    image = observation[key].copy()
                    image[r * patch:(r + 1) * patch, c * patch:(c + 1) * patch] = fills[key][r * patch:(r + 1) * patch, c * patch:(c + 1) * patch]
                    deltas[n, cam, r, c] = target(model.predict_chunk({**observation, key: image})) - base
    finally:
        model.initialize = None
    return deltas.mean(0), deltas.std(0)

def pool(map224, cells=8):
    side = map224.shape[-1] // cells
    return map224.reshape(*map224.shape[:-2], cells, side, cells, side).mean((-3, -1))

def agreement(a, b):
    """Spearman rank correlation over the cells of two maps."""
    rank = lambda v: np.argsort(np.argsort(v.ravel())).astype(np.float64)
    return float(np.corrcoef(rank(a), rank(b))[0, 1])

def randomised(model, layers):
    """Context manager: re-initialise the last `layers` expert layers, restore on exit."""
    import copy
    from contextlib import contextmanager

    @contextmanager
    def ctx():
        expert = model.policy.model.vlm_with_expert.lm_expert.layers
        saved = [copy.deepcopy(layer.state_dict()) for layer in expert[len(expert) - layers:]]
        try:
            for layer in expert[len(expert) - layers:]:
                for p in layer.parameters():
                    p.data.normal_(0, float(p.data.std()) or 0.02)
            yield
        finally:
            for layer, state in zip(expert[len(expert) - layers:], saved):
                layer.load_state_dict(state)

    return ctx()

def figures(model, ds, row, out, k_noise=4):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from attention import attention, kinds, overlay, to_grid

    out.mkdir(parents=True, exist_ok=True)
    obs, noise = ds.observation(row), ds.predicts["noise"][row]
    episode, step = ds.index[row]
    tag = f"ep{episode} step{step} gripper0"
    cam0 = obs[IMAGE_KEYS[0]]
    mean_frames = [ds.predicts[key][ds.index[:, 0] == episode].mean(0).astype(np.uint8) for key in IMAGE_KEYS]

    att = attention(model, obs, noise)["prefix"].astype(np.float32)
    n = att.shape[-1]
    att_grid = to_grid(att[31].mean(0)[n - 1], 0, kinds(n))
    sal = saliency(model, obs, gripper0, noise)
    igs = {kind: integrated_gradients(model, obs, gripper0, noise, kind, mean_frames=mean_frames) for kind in ("black", "blur", "mean")}
    occ_mean, occ_std = occlusion(model, obs, gripper0, noise, k_noise=k_noise)

    # (a) four methods, same frame, pooled to 8×8 on cam0
    maps = {"attention (state row L31)": att_grid, "saliency": pool(sal[0]), "IG blur": np.abs(pool(igs["blur"][0][0])), "occlusion |mean|": np.abs(occ_mean[0])}
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.4))
    for ax, (name, grid) in zip(axes, maps.items()):
        ax.imshow(overlay(cam0, grid)); ax.set_title(name); ax.axis("off")
    fig.suptitle(f"Four maps, {tag}"); fig.savefig(out / "methods_cam0.png", dpi=100); plt.close(fig)

    # (b) IG baselines with completeness
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.4))
    for ax, (kind, (ig, (total, f)) ) in zip(axes, igs.items()):
        ax.imshow(overlay(cam0, np.abs(pool(ig[0])))); ax.set_title(f"IG {kind}: Σ={total:.3f}, f(x)−f(x′)={f:.3f}"); ax.axis("off")
    fig.suptitle(f"IG baselines, {tag}"); fig.savefig(out / "ig_baselines.png", dpi=100); plt.close(fig)

    # (c) occlusion mean and std, both cameras
    fig, axes = plt.subplots(2, 2, figsize=(8, 8))
    for cam in range(2):
        axes[cam, 0].imshow(overlay(obs[IMAGE_KEYS[cam]], np.abs(occ_mean[cam]))); axes[cam, 0].set_title(f"occlusion |mean| cam{cam}")
        axes[cam, 1].imshow(overlay(obs[IMAGE_KEYS[cam]], occ_std[cam])); axes[cam, 1].set_title(f"occlusion std cam{cam} (k={k_noise})")
        for ax in axes[cam]: ax.axis("off")
    fig.suptitle(f"Occlusion, {tag}"); fig.savefig(out / "occlusion.png", dpi=100); plt.close(fig)

    # (d) randomisation test
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.4))
    for ax, layers in zip(axes, (0, 4, 16, 32)):
        with randomised(model, layers):
            grid = pool(saliency(model, obs, gripper0, noise)[0])
        ax.imshow(overlay(cam0, grid)); ax.set_title(f"{layers} expert layers random, ρ={agreement(grid, maps['saliency']):.2f}"); ax.axis("off")
    fig.suptitle(f"Randomisation test, {tag}"); fig.savefig(out / "randomisation.png", dpi=100); plt.close(fig)
    return maps, igs, (occ_mean, occ_std)

def main():
    from common import load_smolvla

    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parents[1] / "runs/interp/libero_spatial-0/artifacts")
    parser.add_argument("--row", type=int, default=3)
    parser.add_argument("--frames", type=int, default=4, help="predict rows (every 5th) for the agreement table; occlusion uses the recorded noise only")
    parser.add_argument("--k-noise", type=int, default=4)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "figures")
    args = parser.parse_args()
    ds, model = load(args.data), load_smolvla()
    for p in model.policy.parameters():
        p.requires_grad_(False)
    maps, igs, _ = figures(model, ds, args.row, args.out, args.k_noise)
    for kind, (_, (total, f)) in igs.items():
        print(f"IG {kind:5s} completeness: sum={total:.4f} f(x)-f(x')={f:.4f}")
    pairs, names = {}, list(maps)
    for row in range(0, 5 * args.frames, 5):
        obs, noise = ds.observation(row), ds.predicts["noise"][row]
        m = {"saliency": pool(saliency(model, obs, gripper0, noise)[0]), "IG blur": np.abs(pool(integrated_gradients(model, obs, gripper0, noise, steps=8)[0][0])),  # shortcut: 8 IG steps for the table, 32 in the figure
             "occlusion |mean|": np.abs(occlusion(model, obs, gripper0, noise, k_noise=1)[0][0])}
        for i, a in enumerate(m):
            for b in list(m)[i + 1:]:
                pairs.setdefault(f"{a} vs {b}", []).append(agreement(m[a], m[b]))
    print(f"agreement over {args.frames} frames (Spearman, cam0):")
    for name, values in pairs.items():
        print(f"  {name:28s} mean={np.mean(values):+.2f} range=[{min(values):+.2f}, {max(values):+.2f}]")
    print("figures in", args.out)

if __name__ == "__main__":
    main()
