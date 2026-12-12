import argparse
import copy
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from classifier import FailureClassifier
from reachability import IMAGES, Actor, Critic, current, imagine, latent_dim, margin
from train.train_world_model import load
from world_model import Encoder, WorldModel

def start(episodes, size, encoder, mean, std, history, device):
    picks = [(e, np.random.randint(1, len(episodes[e]["action"]) - history + 1)) for e in np.random.randint(len(episodes), size=size)]
    get = lambda key, shift=0: torch.from_numpy(np.stack([episodes[e][key][s - shift:s - shift + history] for e, s in picks])).to(device)
    front, wrist = (encoder(get(key).flatten(0, 1)).unflatten(0, (size, history)) for key in IMAGES)
    return front, wrist, (get("state").float() - mean) / std, get("action", 1).float()

def soft_update(target, source, tau):
    for t, s in zip(target.parameters(), source.parameters()):
        t.data.lerp_(s.data, tau)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--world-model", required=True)
    parser.add_argument("--classifier", required=True)
    parser.add_argument("--out", default="checkpoints/reachability.pt")
    parser.add_argument("--iterations", type=int, default=100000)
    parser.add_argument("--rollouts", type=int, default=32)
    parser.add_argument("--horizon", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--capacity", type=int, default=100000)
    parser.add_argument("--save-every", type=int, default=1000)
    parser.add_argument("--history", type=int, default=3)
    parser.add_argument("--gamma", type=float, default=0.9999)
    parser.add_argument("--tau", type=float, default=0.005)
    parser.add_argument("--noise", type=float, default=0.1)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")

    checkpoint = torch.load(args.world_model, map_location=device)
    model = WorldModel(checkpoint["state_dim"], checkpoint["action_dim"], history=args.history).to(device).eval()
    model.load_state_dict(checkpoint["model"])
    mean, std = checkpoint["state_mean"].to(device), checkpoint["state_std"].to(device)
    classifier = FailureClassifier().to(device).eval()
    classifier.load_state_dict(torch.load(args.classifier, map_location=device)["model"])
    encoder = Encoder().to(device)
    episodes = load(args.data, (*IMAGES, "state", "action"))

    dim = latent_dim(checkpoint["state_dim"])
    actor, critic = Actor(dim, checkpoint["action_dim"]).to(device), Critic(dim, checkpoint["action_dim"]).to(device)
    actor_target, critic_target = copy.deepcopy(actor), copy.deepcopy(critic)
    actor_optimizer = torch.optim.AdamW(actor.parameters(), lr=1e-4)
    critic_optimizer = torch.optim.AdamW(critic.parameters(), lr=1e-3)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    buffer = None
    for iteration in range(1, args.iterations + 1):
        with torch.no_grad():
            if (iteration - 1) % args.horizon == 0:
                history = start(episodes, args.rollouts, encoder, mean, std, args.history, device)
            z, value = current(history), margin(classifier, history)
            action = actor(z)
            action = (action + args.noise * torch.randn_like(action)).clamp(-1, 1)
            history = imagine(model, history, action)
            transition = (z, action, value, current(history))
        buffer = transition if buffer is None else tuple(torch.cat([b, t])[-args.capacity:] for b, t in zip(buffer, transition))

        index = torch.randint(len(buffer[0]), (args.batch_size,), device=device)
        z, action, value, next_z = (b[index] for b in buffer)
        with torch.no_grad():
            target = (1 - args.gamma) * value + args.gamma * torch.minimum(value, critic_target(next_z, actor_target(next_z)))
        critic_loss = F.mse_loss(critic(z, action), target)
        critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        critic_optimizer.step()
        actor_loss = -critic(z, actor(z)).mean()
        actor_optimizer.zero_grad(set_to_none=True)
        actor_loss.backward()
        actor_optimizer.step()
        soft_update(actor_target, actor, args.tau)
        soft_update(critic_target, critic, args.tau)

        if iteration % args.save_every == 0:
            print(f"iteration {iteration} critic {critic_loss.item():.4f} actor {actor_loss.item():.4f}", flush=True)
            torch.save({"actor": actor.state_dict(), "critic": critic.state_dict()}, out)

if __name__ == "__main__":
    main()
