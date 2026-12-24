"""Module 0: tensor census of one SmolVLA forward pass."""

from pathlib import Path

import numpy as np

def shapes(x):
    import torch

    if isinstance(x, torch.Tensor):
        return tuple(x.shape)
    if isinstance(x, (list, tuple)):
        return [shapes(y) for y in x]
    return None

def token_map(total, lang, images):
    """Prefix ranges (start, end, kind), end exclusive; `lang` is the language mask row (1 = real token)."""
    size = (total - len(lang) - 1) // images
    ranges = [(i * size, (i + 1) * size, f"cam{i}") for i in range(images)]
    start = images * size
    real = int(sum(lang))
    ranges.append((start, start + real, "lang"))
    if real < len(lang):
        ranges.append((start + real, start + len(lang), "lang_pad"))
    ranges.append((total - 1, total, "state"))
    return ranges

def census(model, observation):
    import torch
    from lerobot.policies.smolvla.modeling_smolvla import make_att_2d_masks
    from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

    policy, net = model.policy, model.policy.model
    modules, flow = [], []

    def record(name):
        def hook(module, inputs, output):
            modules.append((name, shapes(inputs), shapes(output), sum(p.numel() for p in module.parameters(recurse=False))))

        return hook

    handles = [module.register_forward_hook(record(name)) for name, module in net.named_modules() if name]
    denoise = net.denoise_step

    def traced(x_t, timestep, **kwargs):
        v_t = denoise(x_t=x_t, timestep=timestep, **kwargs)
        flow.append((len(flow), float(timestep[0]), float(x_t.norm()), float(v_t.norm())))
        return v_t

    net.denoise_step = traced
    try:
        model.predict_chunk(observation)
    finally:
        net.denoise_step = denoise
        for handle in handles:
            handle.remove()

    with torch.no_grad():
        batch = model.batch(observation)
        images, masks = policy.prepare_images(batch)
        tokens, lang = batch[OBS_LANGUAGE_TOKENS], batch[OBS_LANGUAGE_ATTENTION_MASK]
        _, pad, att = net.embed_prefix(images, masks, tokens, lang, state=policy.prepare_state(batch))
        mask = make_att_2d_masks(pad, att)[0].cpu().numpy()
    return {
        "modules": modules,
        "token_map": token_map(pad.shape[1], lang[0].tolist(), len(images)),
        "token_ids": tokens[0].tolist(),
        "mask": mask,
        "flow": flow,
    }

def save_mask(mask, ranges, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(mask, cmap="Blues", interpolation="nearest")
    for start, end, kind in ranges:
        ax.axvline(end - 0.5, color="k", lw=0.5)
        ax.axhline(end - 0.5, color="k", lw=0.5)
        ax.text((start + end) / 2, -2, kind, ha="center", va="bottom", fontsize=7)
    ax.set_xlabel("keys (read)")
    ax.set_ylabel("queries (reading)")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)

def main():
    from common import load_smolvla, synthetic_observation

    model = load_smolvla()
    out = census(model, synthetic_observation())
    print("\nmodules (depth <= 2, first call; calls = times run per env step):")
    seen = {}
    for name, inputs, outputs, params in out["modules"]:
        if name.count(".") <= 2:
            seen.setdefault(name, [inputs, outputs, params, 0])[3] += 1
    for name, (inputs, outputs, params, calls) in seen.items():
        print(f"  {name:45s} in={inputs} out={outputs} params={params} calls={calls}")
    print("\ntoken map:")
    for start, end, kind in out["token_map"]:
        print(f"  {kind:8s} {start:4d} - {end - 1:4d}  ({end - start} tokens)")
    print(f"  language ids: {out['token_ids']}")
    print("\nflow:")
    for step, t, x_norm, v_norm in out["flow"]:
        print(f"  step {step}  t={t:.2f}  |x_t|={x_norm:8.3f}  |v_t|={v_norm:8.3f}")
    figures = Path(__file__).parent / "figures"
    figures.mkdir(exist_ok=True)
    save_mask(out["mask"], out["token_map"], figures / "mask.png")
    print(f"\nmask: {out['mask'].shape} saved to {figures / 'mask.png'}")

if __name__ == "__main__":
    main()
