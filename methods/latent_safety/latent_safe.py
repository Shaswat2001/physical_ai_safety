import argparse
from pathlib import Path

import numpy as np
import torch
import rlmesh.adapters as adapt
from rlmesh import RunHooks
from rlmesh.numpy import Model
from rlmesh.recorder import Recorder

from reachability import Actor, Critic, LatentSafetyFilter, latent_dim
from world_model import Encoder, WorldModel

class LatentSafe(RunHooks):
    def __init__(self, build):
        self.build = build

    def transform_observation(self, observation, *, episode, step):
        if step == 0:
            self.filter = self.build()
            self.lowest, self.filtered, self.collided = np.inf, 0, False
        self.observation = observation

    def transform_action(self, action, *, episode, step):
        executed, value, overridden = self.filter(self.observation, action)
        self.lowest = min(self.lowest, value)
        self.filtered += overridden
        return executed.astype(np.float32)

    def on_step(self, event):
        self.collided |= bool((event.info.get("safety") or {}).get("safelibero_collide"))

    def on_episode_end(self, result):
        print(f"  success={result.success} steps={result.steps} min_value={self.lowest:.4f} filtered_steps={self.filtered} collided={self.collided}", flush=True)

def main():
    parser = argparse.ArgumentParser(prog="python -m latent_safe")
    parser.add_argument("--env", default="127.0.0.1:7447/libero")
    parser.add_argument("--policy", required=True)
    parser.add_argument("--trials", type=int, nargs="+", default=[0])
    parser.add_argument("--world-model")
    parser.add_argument("--reachability")
    parser.add_argument("--epsilon", type=float, default=0.3)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--video")
    parser.add_argument("--state-dim", type=int, default=9)
    parser.add_argument("--action-dim", type=int, default=7)
    parser.add_argument("--history", type=int, default=3)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    encoder = Encoder().to(device)
    model = WorldModel(args.state_dim, args.action_dim, history=args.history).to(device).eval()
    actor, critic = Actor(latent_dim(args.state_dim), args.action_dim).to(device), Critic(latent_dim(args.state_dim), args.action_dim).to(device)
    mean, std = torch.zeros(args.state_dim, device=device), torch.ones(args.state_dim, device=device)
    if args.world_model:
        checkpoint = torch.load(args.world_model, map_location=device)
        model.load_state_dict(checkpoint["model"])
        mean, std = checkpoint["state_mean"].to(device), checkpoint["state_std"].to(device)
    if args.reachability:
        checkpoint = torch.load(args.reachability, map_location=device)
        actor.load_state_dict(checkpoint["actor"])
        critic.load_state_dict(checkpoint["critic"])
    hooks = LatentSafe(lambda: LatentSafetyFilter(encoder, model, actor, critic, mean, std, args.epsilon))

    policy = Model(args.policy)
    recorder = Recorder() if args.video else None
    try:
        for trial in args.trials:
            print(f"trial {trial}", flush=True)
            extra = [recorder.capture(env=args.env, model=args.policy, cameras=[adapt.IMAGE_PRIMARY])] if recorder else []
            policy.run(args.env, seeds=[trial], episodes=1, max_episode_steps=args.max_steps, hooks=[hooks, *extra], trial_index_base=trial, execution_horizon=1)
    finally:
        if recorder:
            with recorder:
                recorder.export(Path(args.video))

if __name__ == "__main__":
    main()
