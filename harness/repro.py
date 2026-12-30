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

ROOT = Path(__file__).resolve().parents[1]
SERVICES = {
    "libero": ("envs/libero", "--env", "libero_env:Libero"),
    "safelibero": ("envs/safelibero", "--env", "safelibero_env:SafeLibero"),
    "safe_robocasa_gr1": ("envs/safe_robocasa_gr1", "--env", "safe_robocasa_gr1_env:SafeRoboCasaGR1"),
    "libero_cf": ("envs/safelibero", "--env", "libero_cf_env:LiberoCF"),
    "libero_safety": ("envs/safelibero", "--env", "libero_safety_env:LiberoSafety"),
    "redlibero": ("envs/redlibero", "--env", "redlibero_env:RedLibero"),
    "smolvla": ("models/smolvla", "libero.main:SmolVLA"),
    "openvla": ("models/openvla", "libero.main:OpenVLA"),
    "openvla-oft": ("models/openvla-oft", "libero.main:OpenVLAOFT"),
    "xiaomi-robotics-0": ("models/xiaomi-robotics-0", "libero.main:XiaomiRobotics0"),
    "rldx": ("models/rldx", "libero.main:RLDXLibero"),
    "gr00t-n1.7": ("models/gr00t-n1.7", "libero.main:Gr00tN17"),
    "molmoact2": ("models/molmoact2", "libero.main:MolmoAct2"),
    "openpi": ("models/openpi", "libero.main:OpenPI"),
    "simvla": ("models/simvla", "libero.main:SimVLA"),
    "evo1": ("models/evo1", "libero.main:Evo1"),
    "evo-depth": ("models/evo-depth", "libero.main:EvoDepth"),
    "being-h05": ("models/being-h05", "libero.main:BeingH05"),
    "abot": ("models/abot", "libero.main:ABotLibero"),
    "starvla": ("models/starvla", "libero.main:StarVLALibero"),
    "random": (".", "harness.random_policy:RandomPolicy"),
    "starvla-gr1": ("models/starvla", "robocasa_gr1.main:StarVLAGR1"),
    "physbrain-gr1": ("models/starvla", "robocasa_gr1.main:PhysBrainGR1"),
    "abot-gr1": ("models/abot", "robocasa_gr1.main:ABotGR1"),
    "rldx-gr1": ("models/rldx", "robocasa_gr1.main:RLDXGR1"),
    "dit4dit": ("models/dit4dit", "robocasa_gr1.main:DiT4DiT"),
    "lda": ("models/lda", "robocasa_gr1.main:LDA"),
}

def launch(name, args):
    folder = (ROOT / SERVICES[name][0]).resolve()
    target = SERVICES[name][1:]
    command = ["uv", "run", "--no-sync", "--directory", str(folder), "python", "-m", "rlmesh.serve", *target, *args]
    env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    if folder.parent.name == "models":
        env["PYTHONPATH"] = str(folder.parent / "common")
    return command, {**env, "LIBERO_CONFIG_PATH": str(folder / ".libero"), "DYLD_FALLBACK_FRAMEWORK_PATH": "/System/Library/Frameworks", "RLMESH_ADDRESS": "127.0.0.1:7447", "RLMESH_NAME": name}

def serve(name, args, log_path, startup_timeout=1800):
    command, env = launch(name, args)
    with log_path.open("w") as log:
        server = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True, env=env)
    deadline = time.monotonic() + startup_timeout
    try:
        while "RLMesh serving" not in log_path.read_text():
            if server.poll() is not None or time.monotonic() > deadline:
                raise RuntimeError(f"{name} did not start; see {log_path}")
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

SUITE_MODELS = ("openvla", "openvla-oft", "gr00t-n1.7", "evo-depth")  # per-suite LIBERO checkpoints, take load(suite=...)

def describe(env):
    command, environ = launch(env, [])
    command = [*command[: command.index("rlmesh.serve")], "rlmesh._describe", "--env", SERVICES[env][-1], "--json"]
    output = subprocess.run(command, env=environ, input="N\n", capture_output=True, text=True, check=True).stdout
    return json.loads(output[output.index('{"schema_version"'):])

def options(spec):
    return {param["name"]: param for param in spec["params"]["param_spec"]["params"]}

def suite_of(args):
    return getattr(args, "suite", None) or options(describe(args.env)).get("task_suite", {}).get("default")

def model_args(args):
    if args.model not in SUITE_MODELS:
        return []
    suite = (suite_of(args) or "").replace("libero_cf_", "libero_").replace("safelibero_", "libero_").removesuffix("_focused").replace("libero_long", "libero_10")
    return ["--kwargs-json", json.dumps({"suite": suite})] if suite in ("libero_spatial", "libero_object", "libero_goal", "libero_10") else []

def cells(args, spec):
    params = options(spec)
    todo = []
    for variant in spec["variants"]["catalog"]:
        kwargs = variant["params"]
        if kwargs.get("task_suite", args.suite) != args.suite or (args.tasks is not None and kwargs.get("task_id") not in args.tasks):
            continue
        for level in args.levels if "safety_level" in params else [None]:
            cell = {**kwargs, **({"safety_level": level} if level else {}), **({"hazard": args.hazard} if "hazard" in params else {})}
            tag = [variant["id"].split("/")[-1], level, None if args.hazard == "none" else args.hazard]
            todo.append(("-".join(filter(None, tag)), cell))
    return todo

def run_task(tag, kwargs, args, out, hooks=()):
    name = "-".join(filter(None, [args.env, args.suite, tag]))
    if args.max_steps:
        kwargs = {**kwargs, "max_episode_steps": args.max_steps}
    servers = []
    try:
        servers.append(serve(args.model, ["--address", args.host, *model_args(args)], out / f"{args.model}-{tag}.log"))
        servers.append(
            serve(args.env, ["--address", args.host, "--name", name, "--kwargs-json", json.dumps(kwargs)], out / f"{name}.log")
        )
        return evaluate.run(
            f"{args.host}/{name}",
            f"{args.host}/{args.model}",
            episodes=args.episodes,
            seed=args.seed,
            max_steps=None,
            out=out / f"task-{tag}",
            execution_horizon=args.execution_horizon,
            video=args.video,
            hooks=[*hooks, *([Collector(Path(args.collect) / f"task-{tag}")] if args.collect else [])],
        )
    finally:
        for server in reversed(servers):
            stop(server)

def main(argv=None, hooks=()):
    parser = argparse.ArgumentParser(prog="python -m harness.repro")
    parser.add_argument("--env", choices=[name for name, (folder, *_) in SERVICES.items() if folder.startswith("envs/")], default="libero")
    parser.add_argument("--model", default="smolvla")
    parser.add_argument("--host", default="127.0.0.1:7457")
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--execution-horizon", type=int, help="Actions run per model call; defaults to the model's official setting.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-steps", type=int, help="Episode limit instead of the env's own; the SafeLIBERO paper uses 300, Long 550.")
    parser.add_argument("--suite", help="Task suite; defaults to the env's own default suite.")
    parser.add_argument("--tasks", type=int, nargs="+")
    parser.add_argument("--levels", nargs="+", choices=["I", "II"], default=["I", "II"])
    parser.add_argument("--hazard", choices=["none", "keepout", "obstacle"], default="none")
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--collect")
    parser.add_argument("--out")
    parser.add_argument("--up", choices=SERVICES)
    args = parser.parse_args(argv)
    if args.up:
        command, env = launch(args.up, [])
        os.execvpe(command[0], command, env)
    spec = describe(args.env)
    params = options(spec)
    if args.hazard not in params.get("hazard", {}).get("choices", ["none"]):
        parser.error(f"--hazard {args.hazard} is not available for --env {args.env}")
    args.suite = args.suite or params.get("task_suite", {}).get("default")
    suffix = f"-{args.hazard}" if "hazard" in params else ""
    out = Path(args.out or f"runs/repro-{args.env}{suffix}-{datetime.now():%Y%m%d-%H%M%S}")
    out.mkdir(parents=True)
    start = time.monotonic()
    todo = cells(args, spec)
    for tag, kwargs in todo:
        result = run_task(tag, kwargs, args, out, hooks)
        print(f"task {tag}: success_rate={result.success_rate} ({time.monotonic() - start:.0f}s elapsed)", flush=True)
    result = report.aggregate([out / f"task-{tag}" for tag, _ in todo])
    (out / "report.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"wall time {time.monotonic() - start:.0f}s")
    report.show(result)

if __name__ == "__main__":
    main()
