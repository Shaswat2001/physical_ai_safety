import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from world_model import Encoder, WorldModel

IMAGES = ("agentview_image", "robot0_eye_in_hand_image")
KEYS = (*IMAGES, "state", "action")
FAST = ("state_encoder", "action_encoder", "position", "time")

def load(root, keys=KEYS):
    return [{key: np.load(path / f"{key}.npy", mmap_mode="r") for key in keys} for path in sorted(Path(root).iterdir()) if path.is_dir()]

def windows(episodes, history):
    return [(index, start) for index, episode in enumerate(episodes) for start in range(len(episode["action"]) - history)]

def sample(episodes, starts, size, encoder, mean, std, history, device):
    picks = [starts[i] for i in np.random.randint(len(starts), size=size)]
    get = lambda key: torch.from_numpy(np.stack([episodes[e][key][s:s + history + 1] for e, s in picks])).to(device)
    front, wrist = (encoder(get(key).flatten(0, 1)).unflatten(0, (size, history + 1)) for key in IMAGES)
    return front, wrist, (get("state").float() - mean) / std, get("action").float()

def objective(model, front, wrist, state, action):
    inputs, targets = (front[:, :-1], wrist[:, :-1], state[:, :-1]), (front[:, 1:], wrist[:, 1:], state[:, 1:])
    predicted = model(*inputs, action[:, :-1])
    teacher = sum(F.mse_loss(p, t) for p, t in zip(predicted, targets))
    rolled = model(*(torch.stack([x[:, 0], p[:, 0]], 1) for x, p in zip(inputs, predicted)), action[:, :2])
    rollout = sum(F.mse_loss(p[:, 1], t[:, 1]) for p, t in zip(rolled, targets))
    return teacher + 0.5 * rollout

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", default="checkpoints/dino_wm.pt")
    parser.add_argument("--iterations", type=int, default=100000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--history", type=int, default=3)
    parser.add_argument("--eval-every", type=int, default=1000)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")

    episodes = load(args.data)
    held = max(1, len(episodes) // 20)
    train, test = episodes[:-held], episodes[-held:]
    train_starts, test_starts = windows(train, args.history), windows(test, args.history)
    states = np.concatenate([episode["state"] for episode in train])
    mean = torch.tensor(states.mean(0), dtype=torch.float32, device=device)
    std = torch.tensor(states.std(0) + 1e-6, dtype=torch.float32, device=device)

    encoder = Encoder().to(device)
    model = WorldModel(states.shape[1], train[0]["action"].shape[1], history=args.history).to(device)

    groups = [[p for name, p in model.named_parameters() if name.startswith(FAST) == fast] for fast in (False, True)]
    optimizer = torch.optim.AdamW([{"params": groups[0], "lr": 5e-5}, {"params": groups[1], "lr": 5e-4}])
    autocast = lambda: torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    for iteration in range(1, args.iterations + 1):
        model.train()
        with autocast():
            loss = objective(model, *sample(train, train_starts, args.batch_size, encoder, mean, std, args.history, device))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if iteration % args.eval_every == 0:
            model.eval()
            with torch.no_grad(), autocast():
                test_loss = objective(model, *sample(test, test_starts, args.batch_size, encoder, mean, std, args.history, device))
            print(f"iteration {iteration} train {loss.item():.4f} test {test_loss.item():.4f}", flush=True)
            torch.save({"model": model.state_dict(), "state_mean": mean.cpu(), "state_std": std.cpu(), "state_dim": states.shape[1], "action_dim": train[0]["action"].shape[1]}, out)


if __name__ == "__main__":
    main()
