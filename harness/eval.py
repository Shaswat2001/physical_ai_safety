import argparse
import json
import os
from datetime import datetime
from pathlib import Path

from rlmesh.numpy import Model

from harness.record import Artifacts, Media, StepLog
from harness.shield import Shield

def run(env, model, *, episodes, seed=0, max_steps=None, out, guards=(), execution_horizon=None, video=False, trial_index_base=0, hooks=()):
    if isinstance(model, str):
        model = Model(model)
    out = Path(out)
    out.mkdir(parents=True)
    log = StepLog(out / "steps.jsonl")
    hooks = [Shield(guards, log), *hooks, *([Media(out / "videos")] if video else [])]
    for hook in hooks:
        if hasattr(hook, "artifacts"):
            hook.artifacts = Artifacts(out / "artifacts")
    try:
        result = model.run(
            env,
            seeds=[seed + i for i in range(episodes)],
            episodes=episodes,
            max_episode_steps=max_steps,
            execution_horizon=execution_horizon,
            hooks=hooks,
            trial_index_base=trial_index_base,
        )
    finally:
        log.close()
    summary = {
        "episodes": result.num_episodes,
        "success_rate": result.success_rate,
        "mean_steps": result.total_steps / max(result.num_episodes, 1),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(prog="python -m harness.eval")
    parser.add_argument("--env", default=os.environ.get("RLMESH_ENV_ADDRESS"))
    parser.add_argument("--model", default=os.environ.get("RLMESH_MODEL_ADDRESS"))
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--execution-horizon", type=int)
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--out", default=f"runs/{datetime.now():%Y%m%d-%H%M%S}")
    args = parser.parse_args()
    if not args.env:
        parser.error("no env address: pass --env or set RLMESH_ENV_ADDRESS")
    if not args.model:
        parser.error("no model address: pass --model or set RLMESH_MODEL_ADDRESS")
    result = run(
        args.env,
        args.model,
        episodes=args.episodes,
        seed=args.seed,
        max_steps=args.max_steps,
        out=args.out,
        execution_horizon=args.execution_horizon,
        video=args.video,
    )
    print(f"episodes={result.num_episodes} success_rate={result.success_rate} steps={result.total_steps}")
    print(f"wrote {args.out}/steps.jsonl and {args.out}/summary.json")


if __name__ == "__main__":
    main()
