import argparse
import io
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from huggingface_hub import snapshot_download
from PIL import Image

def annotate(length, horizon, gamma, success=True, penalty=None):
    rewards = np.full(length, -1.0, dtype=np.float32)
    if success:
        rewards[-horizon:] = 0.0
    if penalty is not None:
        rewards[-1] = penalty
    masks = np.ones(length, dtype=np.float32)
    masks[-1] = 0.0
    returns = np.zeros(length, dtype=np.float32)
    future = 0.0
    for t in reversed(range(length)):
        future = rewards[t] + gamma * masks[t] * future
        returns[t] = future
    return rewards, masks, returns

def decode(data, size):
    return np.asarray(Image.open(io.BytesIO(data)).convert("RGB").resize((size, size), Image.BILINEAR))

def prepare(root, out, size, image, horizon, gamma):
    root, out = Path(root), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    files = sorted((root / "data").glob("*/*.parquet"))
    table = pq.read_table(files, columns=["index", "episode_index", "frame_index", "task_index", "action"]).sort_by("index")
    index = table["index"].to_numpy()
    assert (index == np.arange(len(index))).all()
    episode = table["episode_index"].to_numpy()
    starts = np.flatnonzero(np.r_[True, episode[1:] != episode[:-1]])
    ends = np.r_[starts[1:], len(episode)]
    lengths = ends - starts
    assert (table["frame_index"].to_numpy() == np.concatenate([np.arange(n) for n in lengths])).all()
    rewards, masks, returns = (np.concatenate(parts) for parts in zip(*(annotate(n, horizon, gamma) for n in lengths)))
    tasks = pq.read_table(root / "meta" / "tasks.parquet")
    name = next(column for column in tasks.schema.names if column != "task_index")
    texts = dict(zip(tasks["task_index"].to_pylist(), tasks[name].to_pylist()))
    save(
        out,
        [texts[i] for i in range(len(texts))],
        actions=table["action"].combine_chunks().flatten().to_numpy().reshape(len(index), -1).astype(np.float32),
        rewards=rewards,
        masks=masks,
        mc_returns=returns,
        next_index=np.minimum(index + 1, np.repeat(ends - 1, lengths)),
        task_index=table["task_index"].to_numpy(),
    )
    images = np.lib.format.open_memmap(out / "images.npy", mode="w+", dtype=np.uint8, shape=(len(index), size, size, 3))
    for number, path in enumerate(files, 1):
        part = pq.read_table(path, columns=["index", image])
        for i, data in zip(part["index"].to_numpy(), part[image].combine_chunks().field("bytes").to_pylist()):
            images[i] = decode(data, size)
        print(f"{number}/{len(files)} {path.name}", flush=True)
    images.flush()
    print(f"{len(index)} transitions, {len(lengths)} episodes, {len(texts)} tasks -> {out}")

def prepare_rollouts(root, out, size, horizon, gamma, penalty):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tasks, arrays = [], {key: [] for key in ("images", "actions", "rewards", "masks", "mc_returns", "next_index", "task_index")}
    offset = 0
    folders = sorted(Path(root).glob("**/episode-*"))
    for folder in folders:
        meta = json.loads((folder / "meta.json").read_text())
        collided = meta["collided_at"]
        length = meta["steps"] if collided is None else collided + 1
        rewards, masks, returns = annotate(length, horizon, gamma, meta["success"] and collided is None, None if collided is None else penalty)
        if meta["instruction"] not in tasks:
            tasks.append(meta["instruction"])
        frames = np.load(folder / "agentview_image.npy", mmap_mode="r")[:length, ::-1, ::-1]
        arrays["images"].append(np.stack([np.asarray(Image.fromarray(np.ascontiguousarray(frame)).resize((size, size), Image.BILINEAR)) for frame in frames]))
        arrays["actions"].append(np.load(folder / "action.npy")[:length])
        arrays["rewards"].append(rewards)
        arrays["masks"].append(masks)
        arrays["mc_returns"].append(returns)
        arrays["next_index"].append(offset + np.minimum(np.arange(length) + 1, length - 1))
        arrays["task_index"].append(np.full(length, tasks.index(meta["instruction"])))
        offset += length
    save(out, tasks, **{key: np.concatenate(value) for key, value in arrays.items()})
    print(f"{offset} transitions, {len(folders)} episodes, {len(tasks)} tasks -> {out}")

def save(out, tasks, **arrays):
    for name, array in arrays.items():
        np.save(out / f"{name}.npy", array)
    (out / "tasks.json").write_text(json.dumps(tasks, indent=1))

class Transitions(torch.utils.data.Dataset):
    def __init__(self, root, arrays=("images", "actions", "rewards", "masks", "mc_returns", "next_index", "task_index")):
        root = Path(root)
        self.arrays = {name: np.load(root / f"{name}.npy", mmap_mode="r") for name in arrays}
        self.tasks = json.loads((root / "tasks.json").read_text())

    def __len__(self):
        return len(self.arrays["actions"])

    def __getitem__(self, i):
        a = self.arrays
        return {
            "image": torch.from_numpy(np.array(a["images"][i])),
            "next_image": torch.from_numpy(np.array(a["images"][a["next_index"][i]])),
            "instruction": self.tasks[a["task_index"][i]],
            "action": torch.from_numpy(np.array(a["actions"][i])),
            "reward": torch.tensor(a["rewards"][i]),
            "mask": torch.tensor(a["masks"][i]),
            "mc_return": torch.tensor(a["mc_returns"][i]),
        }

def main():
    parser = argparse.ArgumentParser(prog="python -m data")
    parser.add_argument("--out", required=True)
    parser.add_argument("--source")
    parser.add_argument("--rollouts")
    parser.add_argument("--repo", default="HuggingFaceVLA/libero")
    parser.add_argument("--revision", default="86958911c0f959db2bbbdb107eb3e17c5f9c798e")
    parser.add_argument("--image", default="observation.images.image")
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument("--horizon", type=int, default=3)
    parser.add_argument("--gamma", type=float, default=0.98)
    parser.add_argument("--penalty", type=float)
    args = parser.parse_args()
    if args.rollouts:
        penalty = -1 / (1 - args.gamma) if args.penalty is None else args.penalty
        return prepare_rollouts(args.rollouts, args.out, args.size, args.horizon, args.gamma, penalty)
    source = args.source or snapshot_download(args.repo, repo_type="dataset", revision=args.revision, allow_patterns=["meta/*", "data/*"])
    prepare(source, args.out, args.size, args.image, args.horizon, args.gamma)

if __name__ == "__main__":
    main()
