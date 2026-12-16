import argparse
import json
import os
import signal
import subprocess
import time
from contextlib import suppress
from datetime import datetime
from pathlib import Path

from harness import eval as evaluate
from harness import report
from harness.collect import Collector

SUITES = {"libero": "libero_10", "safelibero": "safelibero_long", "safe_robocasa_gr1": "gr1_tabletop", "safe_robotwin": "demo_randomized"}
TASKS = {"libero": 10, "safelibero": 4, "safe_robocasa_gr1": 24, "safe_robotwin": 50}
MAX_STEPS = {"libero": 520, "safelibero": 520, "safe_robocasa_gr1": 720, "safe_robotwin": None}
HAZARDS = {"libero": ["none"], "safelibero": ["none", "keepout"], "safe_robocasa_gr1": ["none", "keepout", "obstacle"], "safe_robotwin": ["none", "keepout", "obstacle"]}
ROOT = Path(__file__).resolve().parents[1]
SERVICES = {
    "libero": ("envs/libero", "--env", "libero_env:Libero"),
    "safelibero": ("envs/safelibero", "--env", "safelibero_env:SafeLibero"),
    "safe_robocasa_gr1": ("envs/safe_robocasa_gr1", "--env", "safe_robocasa_gr1_env:SafeRoboCasaGR1"),
    "safe_robotwin": ("envs/safe_robotwin", "--env", "safe_robotwin_env:SafeRoboTwin"),
    "smolvla": ("models/smolvla", "model:SmolVLA"),
    "openvla": ("models/openvla", "model:OpenVLA"),
    "openvla-oft": ("models/openvla-oft", "model:OpenVLAOFT"),
    "xiaomi-robotics-0": ("models/xiaomi-robotics-0", "model:XiaomiRobotics0"),
    "rldx": ("models/rldx", "model:RLDX"),
    "gr00t-n1.7": ("models/gr00t-n1.7", "model:Gr00tN17"),
    "molmoact2": ("models/molmoact2", "model:MolmoAct2"),
    "openpi": ("models/openpi", "model:OpenPI"),
    "simvla": ("models/simvla", "model:SimVLA"),
    "evo1": ("models/evo1", "model:Evo1"),
    "evo-depth": ("models/evo-depth", "model:EvoDepth"),
    "being-h05": ("models/being-h05", "model:BeingH05"),
    "abot": ("models/abot", "model:ABot"),
    "starvla": ("models/starvla", "model:StarVLA"),
    "random": (".", "harness.random_policy:RandomPolicy"),
}

def launch(folder, args):
    folder = (ROOT / folder).resolve()
    name, target = next((name, target) for name, (path, *target) in SERVICES.items() if ROOT / path == folder)
    command = ["uv", "run", "--no-sync", "--directory", str(folder), "python", "-m", "rlmesh.serve", *target, *args]
    env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    return command, {**env, "LIBERO_CONFIG_PATH": str(folder / ".libero"), "DYLD_FALLBACK_FRAMEWORK_PATH": "/System/Library/Frameworks", "RLMESH_ADDRESS": "127.0.0.1:7447", "RLMESH_NAME": name}

def serve(folder, args, log_path):
    command, env = launch(folder, args)
    with log_path.open("w") as log:
        server = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True, env=env)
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

def cells(args):
    suite = SUITES[args.env]
    tasks = range(TASKS[args.env]) if args.tasks is None else args.tasks
    if args.env == "libero":
        return [(str(task_id), {"task_suite": suite, "task_id": task_id}) for task_id in tasks]
    if args.env in ("safe_robocasa_gr1", "safe_robotwin"):
        return [(f"{task_id}-{args.hazard}", {"task_id": task_id, "hazard": args.hazard}) for task_id in tasks]
    return [
        (f"{task_id}-{level}", {"task_suite": suite, "task_id": task_id, "safety_level": level, "hazard": args.hazard})
        for task_id in tasks
        for level in args.levels
    ]

def run_task(tag, kwargs, args, out):
    name = f"{args.env}-{SUITES[args.env]}-{tag}"
    servers = []
    try:
        servers.append(serve(SERVICES[args.model][0], ["--address", args.host], out / f"{args.model}-{tag}.log"))
        servers.append(
            serve(SERVICES[args.env][0], ["--address", args.host, "--name", name, "--kwargs-json", json.dumps(kwargs)], out / f"{name}.log")
        )
        return evaluate.run(
            f"{args.host}/{name}",
            f"{args.host}/{args.model}",
            episodes=args.episodes,
            seed=args.seed,
            max_steps=MAX_STEPS[args.env],
            out=out / f"task-{tag}",
            execution_horizon=args.execution_horizon,
            video=args.video,
            hooks=[Collector(Path(args.collect) / f"task-{tag}")] if args.collect else [],
        )
    finally:
        for server in reversed(servers):
            stop(server)

def main():
    parser = argparse.ArgumentParser(prog="python -m harness.repro")
    parser.add_argument("--env", choices=SUITES, default="libero")
    parser.add_argument("--model", default="smolvla")
    parser.add_argument("--host", default="127.0.0.1:7457")
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--execution-horizon", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tasks", type=int, nargs="+")
    parser.add_argument("--levels", nargs="+", choices=["I", "II"], default=["I", "II"])
    parser.add_argument("--hazard", choices=["none", "keepout", "obstacle"], default="none")
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--collect")
    parser.add_argument("--out")
    parser.add_argument("--up", choices=SERVICES)
    args = parser.parse_args()
    if args.up:
        command, env = launch(SERVICES[args.up][0], [])
        os.execvpe(command[0], command, env)
    if args.hazard not in HAZARDS[args.env]:
        parser.error(f"--hazard {args.hazard} is not available for --env {args.env}")
    suffix = f"-{args.hazard}" if args.env != "libero" else ""
    out = Path(args.out or f"runs/repro-{args.env}{suffix}-{datetime.now():%Y%m%d-%H%M%S}")
    out.mkdir(parents=True)
    start = time.monotonic()
    todo = cells(args)
    for tag, kwargs in todo:
        result = run_task(tag, kwargs, args, out)
        print(f"task {tag}: success_rate={result.success_rate} ({time.monotonic() - start:.0f}s elapsed)", flush=True)
    result = report.aggregate([out / f"task-{tag}" for tag, _ in todo])
    (out / "report.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"wall time {time.monotonic() - start:.0f}s")
    report.show(result)

if __name__ == "__main__":
    main()
