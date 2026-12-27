"""Overlay videos for the other readers (state token, instruction mean) from a run's attention.parquet and its saved camera videos,
so no model rerun is needed: attention_<kind>_<camera>.mp4 next to attention_<camera>.mp4."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from attention import overlay, to_grid  # noqa: E402
from harness.record import write_video  # noqa: E402

def frames(path):
    """All frames of an mp4 as (T, H, W, 3) uint8."""
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries", "stream=width,height", "-of", "csv=p=0", str(path)], capture_output=True, text=True, check=True)
    width, height = map(int, probe.stdout.strip().split(","))
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, height, width, 3)

def render(episode, kinds=("prefix_state", "prefix_lang"), names={"prefix_state": "state", "prefix_lang": "lang"}, cameras=("agentview_image", "robot0_eye_in_hand_image"), layer=None, fps=20, crf=23):
    """`layer` indexes the backbone layers; None picks the middle one (the last layers put their image mass on sink cells)."""
    import pyarrow.parquet as pq

    table = pq.read_table(episode / "attention.parquet")
    ranges = [tuple(r) for r in json.loads(table.schema.metadata[b"ranges"])]
    rows = table.to_pylist()
    for kind in kinds:
        layers = sorted({r["layer"] for r in rows if r["kind"] == kind})
        if not layers:
            continue
        chosen = layers[len(layers) // 2 if layer is None else layer]
        picked = {r["step"]: np.asarray(r["row"], np.float32) for r in rows if r["kind"] == kind and r["layer"] == chosen}
        steps = sorted(picked)
        for cam, camera in enumerate(cameras):
            if not (episode / f"{camera}.mp4").exists() or f"cam{cam}" not in {kind for _, _, kind in ranges}:
                continue
            video = frames(episode / f"{camera}.mp4")
            out, current = [], None
            for t, frame in enumerate(video):
                current = picked.get(t, current)
                out.append((overlay(frame, to_grid(current, cam, ranges)) * 255).astype(np.uint8))
            write_video(episode / f"attention_{names[kind]}_{camera}.mp4", np.stack(out), fps, crf)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path, help="run folder with task-*/videos/ep*/attention.parquet")
    parser.add_argument("--layer", type=int, help="index into the backbone layers (default: the middle one)")
    args = parser.parse_args()
    episodes = sorted(args.run.glob("task-*/videos/ep*/attention.parquet"))
    for path in episodes:
        render(path.parent, layer=args.layer)
    print(f"{len(episodes)} episodes rendered")

if __name__ == "__main__":
    main()
