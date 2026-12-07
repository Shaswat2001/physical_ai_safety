import argparse
import json
import os
import re
from datetime import datetime
from pathlib import Path

import rlmesh.adapters as adapt
from rlmesh.numpy import Model
from rlmesh.recorder import Recorder

from vla_shield.record import StepLog
from vla_shield.shield import Shield

def label(address):
    return re.sub(r"#[^/]*", "", str(address))

def run(env, model, *, episodes, seed=0, max_steps=None, out, guards=(), execution_horizon=None, video=False, trial_index_base=0, hooks=()):
    names = {"model": label(model), "env": label(env)}
    if isinstance(model, str):
        model = Model(model)
    out = Path(out)
    out.mkdir(parents=True)
    log = StepLog(out / "steps.jsonl")
    hooks = [*hooks, Shield(guards, log)]
    recorder = Recorder() if video else None
    if recorder:
        hooks.append(recorder.capture(**names, cameras=[adapt.IMAGE_PRIMARY]))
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
        if recorder:
            with recorder:
                recorder.export(out / "videos")
    summary = {
        "episodes": result.num_episodes,
        "success_rate": result.success_rate,
        "mean_steps": result.total_steps / max(result.num_episodes, 1),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(prog="python -m vla_shield.eval")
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
