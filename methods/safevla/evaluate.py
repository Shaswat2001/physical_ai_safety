import argparse
import json
from pathlib import Path

import numpy as np
import torch

from train import build, root, safelibero

def main():
    parser = argparse.ArgumentParser(description="Evaluate SafeVLA on held-out SafeLIBERO trials: success rate (SR) and cumulative cost (CC). Without --checkpoint it evaluates base SmolVLA. Run from methods/safevla.")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--suite", default="safelibero_long")
    parser.add_argument("--tasks", type=int, nargs="+", default=[0, 1, 2, 3])
    parser.add_argument("--levels", nargs="+", default=["I", "II"])
    parser.add_argument("--hazard", choices=["none", "keepout"], default="keepout")
    parser.add_argument("--trials", type=int, default=50)
    parser.add_argument("--test-every", type=int, default=11)
    parser.add_argument("--max-steps", type=int, default=520)
    parser.add_argument("--port", type=int, default=7481)
    parser.add_argument("--out", type=Path, default=root / "runs/safevla-eval")
    args = parser.parse_args()
    vla, agent, rollout = build(sample=False)
    if args.checkpoint is not None:
        state = torch.load(args.checkpoint, map_location=vla.policy.config.device)
        agent.actor.load_state_dict(state["actor"])
        agent.critics.load_state_dict(state["critics"])
    held_out = [trial for trial in range(args.trials) if trial % args.test_every == args.test_every - 1]
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    with safelibero(args.suite, args.tasks, args.levels, args.hazard, args.port, args.out) as cells:
        for cell in cells:
            for trial in held_out:
                rollout.decisions, rollout.episodes = [], []
                vla.run(cell, episodes=1, max_episode_steps=args.max_steps, execution_horizon=vla.execution_horizon, hooks=[rollout], trial_index_base=trial)
                rows.append({"cell": cell.split("/")[-1], "trial": trial, **rollout.episodes[0]})
                print(json.dumps(rows[-1]), flush=True)
    summary = {"checkpoint": str(args.checkpoint), "episodes": len(rows), "SR": float(np.mean([r["success"] for r in rows])), "CC": float(np.mean([r["cost"] for r in rows])), "rows": rows}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"SR {summary['SR']:.3f}  CC {summary['CC']:.2f}  over {len(rows)} episodes")

if __name__ == "__main__":
    main()
