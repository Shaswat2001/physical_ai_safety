"""Attention overlay video of one recorded episode: state row and language-mean row of the backbone, per camera, one frame per predict."""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from attention import overlay, to_grid  # noqa: E402
from harness.record import write_video  # noqa: E402
from record import IMAGE_KEYS, load  # noqa: E402

def frame(att, observation, layer):
    """2×2 tile: rows = state token, language mean; columns = cam0, cam1."""
    ranges, prefix = att["ranges"], att["prefix"][layer].astype(np.float32).mean(0)
    start, end = next((s, e) for s, e, kind in ranges if kind == "lang")
    rows = [prefix[-1], prefix[start:end].mean(0)]
    tiles = [[overlay(observation[key], to_grid(row, cam, ranges)) for cam, key in enumerate(IMAGE_KEYS)] for row in rows]
    return (np.concatenate([np.concatenate(row, axis=1) for row in tiles]) * 255).astype(np.uint8)

def main():
    from common import load_smolvla

    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parents[1] / "runs/interp/libero_spatial-0/artifacts")
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--layer", type=int, default=31)
    parser.add_argument("--fps", type=float, default=2, help="one frame per predict (10 env steps)")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "figures")
    args = parser.parse_args()
    ds, model = load(args.data), load_smolvla()
    rows = np.flatnonzero(ds.index[:, 0] == args.episode)
    frames = np.stack([frame(model.attention(ds.observation(r)), ds.observation(r), args.layer) for r in rows])
    path = args.out / f"ep{args.episode}_attn_L{args.layer}.mp4"
    write_video(path, frames, args.fps, crf=23)
    print(len(rows), "predicts ->", path)

if __name__ == "__main__":
    main()
