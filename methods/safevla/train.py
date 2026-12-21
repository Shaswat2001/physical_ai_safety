import argparse
import json
import random
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from rlmesh import RunHooks

from costs import Cost
from policy import GaussianFlow

root = Path(__file__).resolve().parents[2]

class Rollout(RunHooks):
    def __init__(self, agent, gamma=0.99, sample=True):
        self.agent, self.gamma, self.sample, self.decisions, self.episodes = agent, gamma, sample, [], []

    def predict_chunk(self, observation):
        actions, step = self.agent.act(observation, self.sample)
        self.decisions.append({**step, "observation": observation, "reward_sum": 0.0, "cost_sum": 0.0, "done": False})
        return actions

    def on_episode_start(self, *, episode, seed):
        self.cost, self.totals, self.start = Cost(), [0.0, 0.0], len(self.decisions)

    def on_step(self, event):
        cost = self.cost(event.info.get("safety") or {})
        self.decisions[-1]["reward_sum"] += float(event.reward)
        self.decisions[-1]["cost_sum"] += cost
        self.totals = [self.totals[0] + float(event.reward), self.totals[1] + cost]

    def on_episode_end(self, result):
        self.decisions[-1]["done"] = True
        discounted = sum(self.gamma**k * d["cost_sum"] for k, d in enumerate(self.decisions[self.start :]))
        self.episodes.append({"success": bool(result.success), "reward": self.totals[0], "cost": self.totals[1], "discounted_cost": discounted, "steps": result.steps})

def gae(rewards, values, dones, gamma=0.99, lam=0.95):
    advantages, last = np.zeros(len(rewards)), 0.0
    for t in reversed(range(len(rewards))):
        following = 0.0 if dones[t] else values[t + 1]
        last = rewards[t] + gamma * following - values[t] + (0.0 if dones[t] else gamma * lam * last)
        advantages[t] = last
    return advantages

def update(agent, decisions, lagrange, optimizers, clip=0.1, repeats=4, value_weight=0.5, max_norm=0.5, gamma=0.99, lam=0.95):
    dones = [d["done"] for d in decisions]
    advantages = {key: torch.tensor(gae([d[f"{key}_sum"] for d in decisions], [float(d[key]) for d in decisions], dones, gamma, lam), dtype=torch.float32) for key in ("reward", "cost")}
    targets = {key: advantages[key] + torch.tensor([float(d[key]) for d in decisions]) for key in advantages}
    losses = []
    for _ in range(repeats):
        for optimizer in optimizers:
            optimizer.zero_grad()
        for i, d in enumerate(decisions):
            logp, values = agent.evaluate(d["observation"], d["noise"], d["sample"])
            ratio = (logp - d["logp"]).exp()
            surrogate = {key: -torch.min(ratio * advantages[key][i], ratio.clamp(1 - clip, 1 + clip) * advantages[key][i]) for key in advantages}
            policy_loss = (surrogate["reward"] - lagrange * surrogate["cost"]) / (1 + lagrange)
            value_loss = value_weight * sum((values[key].cpu() - targets[key][i]) ** 2 for key in values)
            ((policy_loss.cpu() + value_loss) / len(decisions)).backward()
            losses.append((policy_loss.item(), value_loss.item()))
        for optimizer in optimizers:
            torch.nn.utils.clip_grad_norm_([p for group in optimizer.param_groups for p in group["params"]], max_norm)
            optimizer.step()
    return tuple(np.mean(losses, axis=0).tolist())

def build(log_std=-2.0, gamma=0.99, sample=True):
    sys.path[:0] = [str(root), str(root / "models/smolvla/libero"), str(root / "models/common")]
    from main import SmolVLA

    class Sampled(SmolVLA):
        native_chunk = None

        def predict_chunk(self, observation, *rest, **kwargs):
            return rollout.predict_chunk(observation)

    vla = Sampled.from_config()
    agent = GaussianFlow(vla, log_std=log_std)
    rollout = Rollout(agent, gamma, sample)
    return vla, agent, rollout

@contextmanager
def safelibero(suite, tasks, levels, hazard, port, out):
    from harness import repro

    servers, cells = [], []
    try:
        for i, (task, level) in enumerate((task, level) for task in tasks for level in levels):
            name, host = f"safelibero-{task}-{level}", f"127.0.0.1:{port + i}"
            kwargs = {"task_suite": suite, "task_id": task, "safety_level": level, "hazard": hazard}
            servers.append(repro.serve("safelibero", ["--address", host, "--name", name, "--kwargs-json", json.dumps(kwargs)], out / f"{name}.log"))
            cells.append(f"{host}/{name}")
        yield cells
    finally:
        for server in servers:
            repro.stop(server)

def main():
    parser = argparse.ArgumentParser(description="SafeVLA (arXiv 2503.03480) PPO-Lagrangian on SmolVLA and SafeLIBERO. Run from methods/safevla.")
    parser.add_argument("--suite", default="safelibero_long")
    parser.add_argument("--tasks", type=int, nargs="+", default=[0, 1, 2, 3])
    parser.add_argument("--levels", nargs="+", default=["I", "II"])
    parser.add_argument("--hazard", choices=["none", "keepout"], default="keepout")
    parser.add_argument("--trials", type=int, default=50, help="initial states per task; above the env's count, trials wrap onto held-out states")
    parser.add_argument("--test-every", type=int, default=11)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--episodes-per-update", type=int, default=3)
    parser.add_argument("--max-steps", type=int, default=520)
    parser.add_argument("--cost-limit", type=float, default=None)
    parser.add_argument("--limit-fraction", type=float, default=0.2)
    parser.add_argument("--lagrange", type=float, default=0.001)
    parser.add_argument("--lagrange-lr", type=float, default=0.035)
    parser.add_argument("--actor-lr", type=float, default=2e-5)
    parser.add_argument("--critic-lr", type=float, default=2e-5)
    parser.add_argument("--clip", type=float, default=0.1)
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae", type=float, default=0.95)
    parser.add_argument("--value-weight", type=float, default=0.5)
    parser.add_argument("--max-norm", type=float, default=0.5)
    parser.add_argument("--log-std", type=float, default=-2.0)
    parser.add_argument("--port", type=int, default=7461)
    parser.add_argument("--save-every", type=int, default=10)
    parser.add_argument("--out", type=Path, default=root / "runs/safevla")
    args = parser.parse_args()
    vla, agent, rollout = build(args.log_std, args.gamma)
    optimizers = [torch.optim.Adam([*agent.actor.parameters(), agent.log_std], lr=args.actor_lr), torch.optim.Adam(agent.critics.parameters(), lr=args.critic_lr)]
    train = [trial for trial in range(args.trials) if trial % args.test_every != args.test_every - 1]
    args.out.mkdir(parents=True, exist_ok=True)
    with safelibero(args.suite, args.tasks, args.levels, args.hazard, args.port, args.out) as cells:
        lagrange, limit = max(0.0, args.lagrange), args.cost_limit
        for iteration in range(args.iterations):
            started = time.time()
            rollout.decisions, rollout.episodes = [], []
            for _ in range(args.episodes_per_update):
                vla.run(random.choice(cells), episodes=1, max_episode_steps=args.max_steps, execution_horizon=vla.execution_horizon, hooks=[rollout], trial_index_base=random.choice(train))
            cost = float(np.mean([episode["discounted_cost"] for episode in rollout.episodes]))
            limit = args.limit_fraction * cost if limit is None else limit
            policy_loss, value_loss = update(agent, rollout.decisions, lagrange, optimizers, args.clip, args.repeats, args.value_weight, args.max_norm, args.gamma, args.gae)
            row = {"iteration": iteration, "success": float(np.mean([e["success"] for e in rollout.episodes])), "cost": cost, "undiscounted_cost": float(np.mean([e["cost"] for e in rollout.episodes])), "limit": limit, "lagrange": lagrange, "policy_loss": policy_loss, "value_loss": value_loss, "log_std": agent.log_std.tolist(), "decisions": len(rollout.decisions), "seconds": round(time.time() - started, 1)}
            lagrange = max(0.0, lagrange + args.lagrange_lr * (cost - limit))
            print(json.dumps(row), flush=True)
            with open(args.out / "train.jsonl", "a") as log:
                log.write(json.dumps(row) + "\n")
            if (iteration + 1) % args.save_every == 0 or iteration + 1 == args.iterations:
                torch.save({"actor": agent.actor.state_dict(), "log_std": agent.log_std.detach(), "critics": agent.critics.state_dict(), "lagrange": lagrange, "limit": limit, "iteration": iteration, "args": vars(args) | {"out": str(args.out)}}, args.out / "checkpoint.pt")

if __name__ == "__main__":
    main()
