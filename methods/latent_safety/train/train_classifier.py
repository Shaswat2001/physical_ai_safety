import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from train.train_world_model import IMAGES, load
from classifier import FailureClassifier
from world_model import Encoder


def margin_loss(value, failure, delta):
    terms = ((-1, value[~failure]), (1, value[failure]))
    return sum(F.relu(delta + sign * part).mean() for sign, part in terms if len(part))

def sample(episodes, frames, size, encoder, device):
    picks = [frames[i] for i in np.random.randint(len(frames), size=size)]
    get = lambda key: torch.from_numpy(np.stack([episodes[e][key][t] for e, t in picks])).to(device)
    return encoder(get(IMAGES[0])), encoder(get(IMAGES[1])), get("failure").bool()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", default="checkpoints/failure_classifier.pt")
    parser.add_argument("--iterations", type=int, default=10000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--eval-every", type=int, default=1000)
    parser.add_argument("--delta", type=float, default=0.75)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")

    episodes = load(args.data, (*IMAGES, "failure"))
    held = max(1, len(episodes) // 20)
    train, test = episodes[:-held], episodes[-held:]
    index = lambda split: [(e, t) for e, episode in enumerate(split) for t in range(len(episode["failure"]))]
    train_frames, test_frames = index(train), index(test)

    encoder = Encoder().to(device)
    classifier = FailureClassifier().to(device)
    optimizer = torch.optim.AdamW(classifier.parameters(), lr=5e-5)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    for iteration in range(1, args.iterations + 1):
        classifier.train()
        front, wrist, failure = sample(train, train_frames, args.batch_size, encoder, device)
        loss = margin_loss(classifier(front, wrist), failure, args.delta)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if iteration % args.eval_every == 0:
            classifier.eval()
            with torch.no_grad():
                front, wrist, failure = sample(test, test_frames, args.batch_size, encoder, device)
                value = classifier(front, wrist)
            accuracy = ((value < 0) == failure).float().mean()
            print(f"iteration {iteration} train {loss.item():.4f} test {margin_loss(value, failure, args.delta).item():.4f} accuracy {accuracy.item():.3f}", flush=True)
            torch.save({"model": classifier.state_dict()}, out)

if __name__ == "__main__":
    main()
