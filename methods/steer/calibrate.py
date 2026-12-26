"""Causal actuator search: which single FFN neurons move the executed chunk, measured, not read from the vocabulary.
Candidates = neurons whose top tokens mention the motion words (from interp/neurons.py's library.parquet) plus a random control
set; each is overwritten with +-2 sigma of its own activation on a few recorded frames (seeded sampler, so predicts are
deterministic); effect = chunk(+a) - chunk(-a) summed over the executed horizon. Writes effects.parquet and actuators.json.
  uv run --no-sync --with scipy --with pyarrow --directory models/smolvla python ../../methods/steer/calibrate.py <run-folders...>"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

root = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(root), str(root / "interp")]

def probe_frames(runs, steps, cameras=("agentview_image", "robot0_eye_in_hand_image")):
    """Model observations rebuilt from recorded episodes (steps.jsonl state + camera mp4 frames)."""
    from render import frames
    from scipy.spatial.transform import Rotation

    out = []
    for run in runs:
        for episode in sorted(run.glob("videos/ep*")):
            records = [json.loads(line) for line in open(run / "steps.jsonl")]
            index = int(episode.name[2:])
            video = {camera: frames(episode / f"{camera}.mp4") for camera in cameras}
            for step in steps:
                rec = next(r for r in records if r["episode"] == index and r["step"] == step)["obs"]
                out.append({"observation.images.image": video[cameras[0]][step], "observation.images.image2": video[cameras[1]][step],
                            "observation.state": np.r_[rec["robot0_eef_pos"], Rotation.from_quat(rec["robot0_eef_quat"]).as_rotvec(), rec["robot0_gripper_qpos"]].tolist(),
                            "instruction": rec["instruction"]})
    return out

def candidates(library, words, cap, control, seed=0):
    """(layer, neuron) rows whose top tokens contain a motion word (most hits first, capped) and a random control set."""
    import pyarrow.parquet as pq

    table = pq.read_table(library).to_pydict()
    hits = [(sum(t.strip().lower() in words for t in tokens), layer, neuron) for layer, neuron, tokens in zip(table["layer"], table["neuron"], table["tokens"])]
    chosen = [(l, n, "word") for c, l, n in sorted(hits, reverse=True)[:cap] if c]
    rng = np.random.default_rng(seed)
    per_layer = max(table["neuron"]) + 1
    chosen += [(int(i // per_layer), int(i % per_layer), "random") for i in rng.choice(len(hits), control, replace=False)]
    return chosen

def sigma(model, observations, predict):
    """Per-neuron std of the down_proj inputs over all tokens of the probe frames: (layers, neurons)."""
    sums, squares, count = {}, {}, 0

    def rec(layer):
        def pre(module, inputs):
            x = inputs[0].detach().float().reshape(-1, inputs[0].shape[-1])
            sums[layer] = sums.get(layer, 0) + x.sum(0)
            squares[layer] = squares.get(layer, 0) + (x * x).sum(0)
            nonlocal count
            count += len(x) if layer == 0 else 0
        return pre

    handles = [m.register_forward_pre_hook(rec(i)) for i, m in enumerate(model.ffn_library()[0])]
    for observation in observations:
        predict(observation)
    for handle in handles:
        handle.remove()
    layers = sorted(sums)
    mean = torch.stack([sums[l] / count for l in layers])
    return (torch.stack([squares[l] / count for l in layers]) - mean**2).clamp_min(0).sqrt().cpu().numpy()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", type=Path, nargs="+", help="task folders with steps.jsonl and videos/ep*/<camera>.mp4")
    parser.add_argument("--steps", type=int, nargs="+", default=[0, 40, 80, 120])
    parser.add_argument("--words", nargs="+", default=["up", "down", "left", "right", "stop", "slow", "fast", "back", "forward", "away"])
    parser.add_argument("--cap", type=int, default=300)
    parser.add_argument("--control", type=int, default=100)
    parser.add_argument("--sigmas", type=float, default=2.0)
    parser.add_argument("--library", type=Path, default=root / "runs/neurons-smolvla/library.parquet")
    parser.add_argument("--out", type=Path, default=root / "runs/steer-calibrate-smolvla")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    from common import load_smolvla

    model = load_smolvla()
    horizon = model.execution_horizon
    observations = probe_frames(args.runs, args.steps)
    print(f"{len(observations)} probe frames", flush=True)

    def predict(observation, alpha=None, neurons={}):
        torch.manual_seed(0)
        with model.steering() as knob:
            knob["alpha"], knob["neurons"] = alpha, neurons
            return np.asarray(model.predict_chunk(observation))[:horizon]

    with torch.no_grad():
        std = sigma(model, observations, predict)
        base = [predict(o) for o in observations]
        pool = candidates(args.library, set(args.words), args.cap, args.control)
        print(f"{len(pool)} candidates, sigma median {np.median(std):.3f}", flush=True)
        rows = []
        for i, (layer, neuron, kind) in enumerate(pool):
            a = args.sigmas * max(float(std[layer, neuron]), 0.05)
            for frame, observation in enumerate(observations):
                delta = (predict(observation, a, {layer: [neuron]}) - predict(observation, -a, {layer: [neuron]})).sum(0)
                rows.append({"layer": layer, "neuron": neuron, "kind": kind, "alpha": a, "frame": frame, "dx": delta[0], "dy": delta[1], "dz": delta[2], "drot": float(np.abs(delta[3:6]).sum()), "dgrip": float(np.abs(delta[6:]).sum())})
            if i % 20 == 0:
                print(f"{i}/{len(pool)}", flush=True)

    import pyarrow as pa
    import pyarrow.parquet as pq

    table = pa.Table.from_pylist(rows)
    pq.write_table(table, args.out / "effects.parquet")
    report(rows, args.out / "actuators.json")

def report(rows, path, top=10):
    """Rank neurons per axis by consistent signed effect relative to the rest of the action; random set as the noise floor."""
    by = {}
    for r in rows:
        by.setdefault((r["layer"], r["neuron"], r["kind"]), []).append(r)
    scored = {}
    for key, rs in by.items():
        xyz = np.array([[r["dx"], r["dy"], r["dz"]] for r in rs])
        rest = np.array([r["drot"] + r["dgrip"] for r in rs]).mean() + 1e-3
        scored[key] = {"mean": xyz.mean(0), "consistency": np.abs(np.sign(xyz).mean(0)), "rest": rest, "alpha": rs[0]["alpha"]}
    random = np.array([np.abs(v["mean"]) for k, v in scored.items() if k[2] == "random"])
    print(f"\nnoise floor (random neurons): |mean dxyz| median {np.median(random, 0).round(4)} p95 {np.percentile(random, 95, 0).round(4)}")
    out = {}
    for name, axis, sign in (("up", 2, 1), ("down", 2, -1), ("left", 1, 1), ("right", 1, -1), ("forward", 0, 1), ("back", 0, -1)):
        ranked = sorted(scored.items(), key=lambda kv: -sign * kv[1]["mean"][axis] * kv[1]["consistency"][axis] / kv[1]["rest"])
        out[name] = [{"layer": k[0], "neuron": k[1], "kind": k[2], "alpha": v["alpha"], "dxyz": v["mean"].round(4).tolist(), "consistency": float(v["consistency"][axis]), "rest": float(v["rest"])} for k, v in ranked[:top]]
        print(f"\n== {name}")
        for e in out[name][:5]:
            print(f"  L{e['layer']:02d} n{e['neuron']:04d} {e['kind']:6s} a={e['alpha']:.2f} dxyz={e['dxyz']} consistency={e['consistency']:.2f} rest={e['rest']:.3f}")
    path.write_text(json.dumps(out, indent=1))

if __name__ == "__main__":
    main()
