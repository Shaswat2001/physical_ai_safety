import json
import subprocess
from pathlib import Path

import numpy as np
from rlmesh import RunHooks

class StepLog:
    def __init__(self, path):
        self.file = Path(path).open("w")

    def append(self, record):
        self.file.write(json.dumps(record) + "\n")
        self.file.flush()

    def close(self):
        self.file.close()

class Artifacts:
    def __init__(self, out):
        self.out = Path(out)

    def start(self, episode, **info):
        self.folder, self.info, self.rows = self.out / f"ep{episode:05d}", info, []
        self.folder.mkdir(parents=True, exist_ok=True)

    def arrays(self, name, **arrays):
        np.savez_compressed(self.folder / f"{name}.npz", **arrays)

    def step(self, **values):
        self.rows.append(values)

    def finish(self, **info):
        (self.folder / "info.json").write_text(json.dumps({**self.info, **info}, indent=1, default=lambda value: np.asarray(value).tolist()) + "\n")
        if self.rows:
            self.arrays("steps", **{key: np.asarray([row[key] for row in self.rows]) for key in self.rows[0]})

def write_video(path, frames, fps, crf):
    height, width = frames.shape[1:3]
    command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
               "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(crf), "-movflags", "+faststart", str(path)]
    subprocess.run(command, input=np.ascontiguousarray(frames).tobytes(), check=True)

def upside_down(contract):
    tags = (getattr(contract, "metadata", None) or {}).get("rlmesh.adapters.v1.env_tags", {}).get("observation", {})
    return {key for key, tag in (tags.items() if isinstance(tags, dict) else ()) if isinstance(tag, dict) and tag.get("upside_down")}

class Media(RunHooks):
    def __init__(self, out, fps=20, crf=23):
        self.out, self.fps, self.crf = Path(out), fps, crf
        self.frames = {}

    def on_run_start(self, context):
        self.context = context

    def transform_observation(self, observation, *, episode, step):
        if step == 0:
            self.episode, self.frames, self.flip = episode, {}, upside_down(self.context.contract)
        for key, value in (observation if isinstance(observation, dict) else {"obs": observation}).items():
            if np.ndim(value) >= 2:
                self.frames.setdefault(key, []).append(np.asarray(value))

    def on_episode_end(self, result):
        folder = self.out / f"ep{self.episode:05d}"
        folder.mkdir(parents=True, exist_ok=True)
        arrays = {}
        for key, frames in self.frames.items():
            stack = np.stack(frames)
            if stack.ndim == 4 and stack.shape[-1] == 3 and stack.dtype == np.uint8:
                write_video(folder / f"{key}.mp4", stack[:, ::-1, ::-1] if key in self.flip else stack, self.fps, self.crf)
            else:
                arrays[key] = stack.astype(np.float16) if stack.dtype == np.float32 and stack.ndim == 4 else stack
        if arrays:
            np.savez_compressed(folder / "arrays.npz", **arrays)
