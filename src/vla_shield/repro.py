import argparse
import json
import os
import signal
import subprocess
import time
from contextlib import suppress
from datetime import datetime
from pathlib import Path

from vla_shield import eval as evaluate
from vla_shield import report

SUITE = "libero_10"
MAX_STEPS = 520

def serve(folder, args, log_path):
    with log_path.open("w") as log:
        server = subprocess.Popen(
            ["mise", "-C", folder, "run", "serve", *args], stdout=log, stderr=subprocess.STDOUT, start_new_session=True
        )
    deadline = time.monotonic() + 600
    try:
        while "RLMesh serving" not in log_path.read_text():
            if server.poll() is not None or time.monotonic() > deadline:
                raise RuntimeError(f"{folder} did not start; see {log_path}")
            time.sleep(1)
    except BaseException:
        stop(server)
        raise
    return server

def stop(server):
    with suppress(ProcessLookupError):
        os.killpg(server.pid, signal.SIGTERM)
        try:
            server.wait(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(server.pid, signal.SIGKILL)
    server.wait()

def run_task(task_id, args, out):
    name = f"libero-{SUITE}-{task_id}"
    kwargs = json.dumps({"task_suite": SUITE, "task_id": task_id})
    servers = []
    try:
        servers.append(serve(f"models/{args.model}", ["--address", args.host], out / f"{args.model}-{task_id}.log"))
        servers.append(serve("envs/libero", ["--address", args.host, "--name", name, "--kwargs-json", kwargs], out / f"{name}.log"))
        return evaluate.run(
            f"{args.host}/{name}",
            f"{args.host}/{args.model}",
            episodes=args.episodes,
            seed=args.seed,
            max_steps=MAX_STEPS,
            out=out / f"task-{task_id}",
            execution_horizon=args.execution_horizon,
            video=args.video,
        )
    finally:
        for server in reversed(servers):
            stop(server)

def main():
    parser = argparse.ArgumentParser(prog="python -m vla_shield.repro")
    parser.add_argument("--model", default="smolvla")
    parser.add_argument("--host", default="127.0.0.1:7457")
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--execution-horizon", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tasks", type=int, nargs="+", default=list(range(10)))
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--out", default=f"runs/repro-{datetime.now():%Y%m%d-%H%M%S}")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True)
    start = time.monotonic()
    for task_id in args.tasks:
        result = run_task(task_id, args, out)
        print(f"task {task_id}: success_rate={result.success_rate} ({time.monotonic() - start:.0f}s elapsed)", flush=True)
    result = report.aggregate([out / f"task-{task_id}" for task_id in args.tasks])
    (out / "report.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"wall time {time.monotonic() - start:.0f}s")
    report.show(result)

if __name__ == "__main__":
    main()
