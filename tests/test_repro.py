import json
import os
import re
import shlex
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from support import ROOT, load_module, make_target
from harness import repro


@pytest.mark.parametrize("env, model, env_factory, model_factory, model_project", [
    ("libero", "random", "libero_env:Libero", "harness.random_policy:RandomPolicy", "."),
    ("safelibero", "smolvla", "safelibero_env:SafeLibero", "libero.main:SmolVLA", "models/smolvla"),
])
@pytest.mark.parametrize("gl_override", [None, "egl"])
def test_repro_launches_each_service_in_its_uv_project(
    monkeypatch, tmp_path, env, model, env_factory, model_factory, model_project, gl_override,
):
    from harness import repro

    starts = []
    address = "127.0.0.1:7468"
    task = {"task_suite": {"libero": "libero_10", "safelibero": "safelibero_long"}[env], "task_id": 2}
    if env == "safelibero":
        task.update(safety_level="I", hazard="none")
    name = f"{env}-{task['task_suite']}-2"
    args = SimpleNamespace(
        max_steps=None, env=env, model=model, host=address, episodes=1, seed=0, execution_horizon=1, video=False, collect=None,
        suite=task["task_suite"],
    )

    def popen(command, *, stdout, **options):
        starts.append((list(map(str, command)), options))
        stdout.write("RLMesh serving\n")
        stdout.flush()
        return SimpleNamespace(poll=lambda: None)

    monkeypatch.chdir(ROOT)
    for variable in ("MUJOCO_GL", "LIBERO_CONFIG_PATH", "CMAKE_POLICY_VERSION_MINIMUM", "PYTHONPATH"):
        monkeypatch.delenv(variable, raising=False)
    if gl_override:
        monkeypatch.setenv("MUJOCO_GL", gl_override)
    monkeypatch.setattr(repro.subprocess, "Popen", popen)
    monkeypatch.setattr(repro, "stop", lambda server: None)
    monkeypatch.setattr(repro.evaluate, "run", lambda *args, **kwargs: None)
    repro.run_task("2", task, args, tmp_path)

    expected = [(model_factory, model, model_project), (env_factory, name, f"envs/{env}")]
    assert len(starts) == len(expected)
    for (command, options), (factory, service_name, project) in zip(starts, expected):
        assert "-m" in command and command[command.index("-m") + 1] == "rlmesh.serve", command
        assert factory in command, command
        cwd = Path(options.get("cwd") or ROOT)
        if Path(command[0]).name == "uv":
            assert command[1] == "run", command
            project_flags = [
                command[index + 1] for index, token in enumerate(command)
                if token in {"--project", "--directory"}
            ]
            assert (cwd / (project_flags[0] if project_flags else ".")).resolve() == (ROOT / project).resolve()
        else:
            assert (cwd / command[0]).parent == ROOT / project / ".venv/bin"
        env_vars = options.get("env") or os.environ
        for flag, variable, value in (
            ("--address", "RLMESH_ADDRESS", address), ("--name", "RLMESH_NAME", service_name),
        ):
            actual = command[command.index(flag) + 1] if flag in command else env_vars.get(variable)
            assert actual == value, command
        assert "CMAKE_POLICY_VERSION_MINIMUM" not in env_vars
        if factory == env_factory:
            kwargs = (command[command.index("--kwargs-json") + 1] if "--kwargs-json" in command
                      else env_vars.get("RLMESH_MAKE_KWARGS", "{}"))
            assert json.loads(kwargs) == task
            module_name = factory.split(":")[0]
            module_path = f"{project}/{module_name}.py"
            with monkeypatch.context() as service:
                service.setattr(os, "environ", dict(env_vars))
                service.setattr(sys, "path", sys.path.copy())
                for path in filter(None, env_vars.get("PYTHONPATH", "").split(os.pathsep)):
                    service.syspath_prepend(path)
                service.setitem(sys.modules, "mujoco", ModuleType("mujoco"))
                service.delitem(sys.modules, "libero_env", raising=False)
                load_module(module_path, module_name, service)
                assert os.environ.get("MUJOCO_GL") == (gl_override or "cgl")
                assert os.environ.get("LIBERO_CONFIG_PATH") == str(ROOT / project / ".libero")
                if env == "safelibero":
                    assert Path(sys.modules["libero_env"].__file__) == ROOT / "envs/libero/libero_env.py"
                    assert (ROOT / project / ".vlsa-aegis/safelibero").resolve() in {
                        Path(path).resolve() for path in sys.path
                    }


def test_launch_drops_caller_pythonpath_and_libero_config(monkeypatch):
    monkeypatch.setenv("PYTHONPATH", "/stale/path")
    monkeypatch.setenv("LIBERO_CONFIG_PATH", "/stale/.libero")
    for name, (folder, *_) in repro.SERVICES.items():
        command, env = repro.launch(name, [])
        assert command[:3] == ["uv", "run", "--no-sync"], command
        assert env.get("PYTHONPATH") == (str((ROOT / "models/common").resolve()) if folder.startswith("models/") else None)
        assert env["LIBERO_CONFIG_PATH"] == str((ROOT / folder).resolve() / ".libero")


def describe(env):
    suites = {"libero": ["libero_10", "libero_spatial"], "safelibero": ["safelibero_long", "safelibero_spatial"]}[env]
    params = [{"name": "task_suite", "default": suites[0]}, {"name": "task_id", "default": 0}]
    if env == "safelibero":
        params += [{"name": "safety_level", "choices": ["I", "II"]}, {"name": "hazard", "choices": ["none", "keepout"]}]
    catalog = [{"id": f"{suite}/{task}", "params": {"task_suite": suite, "task_id": task}} for suite in suites for task in range(4)]
    return {"params": {"param_spec": {"params": params}}, "variants": {"catalog": catalog}}


@pytest.fixture
def run_repro(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(repro, "describe", describe)
    monkeypatch.setattr(repro.report, "aggregate", lambda paths: {})
    monkeypatch.setattr(repro.report, "show", lambda result: None)

    def run(*argv):
        calls = []

        def run_task(tag, kwargs, args, out, hooks=()):
            calls.append((kwargs, args, out))
            return SimpleNamespace(success_rate=0.0)

        monkeypatch.setattr(repro, "run_task", run_task)
        monkeypatch.setattr(sys, "argv", ["harness.repro", *argv])
        repro.main()
        return calls

    return run


def test_repro_hazard_choices(run_repro, capsys):
    with pytest.raises(SystemExit) as result:
        run_repro("--help")
    assert result.value.code == 0
    choices = re.search(r"--hazard\s+\{([^}]+)\}", capsys.readouterr().out)
    assert choices is not None, "Missing repro --hazard choices"
    assert set(choices.group(1).split(",")) == {"none", "keepout", "obstacle"}


@pytest.mark.parametrize("options, hazard", [((), "none"), (("--hazard", "keepout"), "keepout")])
def test_repro_passes_hazard_to_safelibero_and_names_run(run_repro, capsys, options, hazard):
    try:
        calls = run_repro("--env", "safelibero", "--tasks", "0", "--levels", "I", *options)
    except SystemExit:
        pytest.fail(f"SafeLIBERO rejected hazard {hazard}: {capsys.readouterr().err}")
    (kwargs, _, out), = calls
    assert kwargs == {"task_suite": "safelibero_long", "task_id": 0, "safety_level": "I", "hazard": hazard}
    assert hazard in re.split(r"[^a-z0-9]+", out.name.casefold())


def test_repro_rejects_keepout_for_libero(run_repro, capsys):
    with pytest.raises(SystemExit) as result:
        run_repro("--env", "libero", "--hazard", "keepout", "--tasks", "0")
    assert result.value.code == 2
    assert "--hazard" in capsys.readouterr().err.splitlines()[-1]


def test_repro_keeps_plain_libero_kwargs_without_a_hazard(run_repro):
    (kwargs, args, _), = run_repro("--env", "libero", "--hazard", "none", "--tasks", "0")
    assert kwargs == {"task_suite": "libero_10", "task_id": 0}
    assert args.execution_horizon is None


def test_root_make_hazards_runs_eighty_safelibero_episodes(run_repro):
    _, recipe = make_target("hazards")
    invocations = [shlex.split(line) for line in recipe.splitlines() if line.strip()]
    assert len(invocations) == 2, invocations
    expected_cells = {(task_id, level) for task_id in range(4) for level in ("I", "II")}
    hazards = set()
    for command in invocations:
        assert "harness.repro" in command and command[command.index("harness.repro") - 1] == "-m"
        assert "--env" in command and command[command.index("--env") + 1] == "safelibero"
        calls = run_repro(*command[command.index("harness.repro") + 1:])
        assert len(calls) == len(expected_cells)
        assert {(kwargs["task_id"], kwargs["safety_level"]) for kwargs, _, _ in calls} == expected_cells
        assert all(args.episodes == 5 and args.model == "smolvla" for _, args, _ in calls)
        run_hazards = {kwargs["hazard"] for kwargs, _, _ in calls}
        assert len(run_hazards) == 1
        hazards.update(run_hazards)
    assert hazards == {"none", "keepout"}



def test_repro_suite_flag_selects_env_suite_and_model_checkpoint(run_repro):
    (kwargs, args, _), = run_repro("--env", "safelibero", "--suite", "safelibero_spatial", "--model", "openvla", "--tasks", "0", "--levels", "I")
    assert kwargs["task_suite"] == "safelibero_spatial"
    assert repro.model_args(args) == ["--kwargs-json", json.dumps({"suite": "libero_spatial"})]
    assert repro.model_args(SimpleNamespace(model="smolvla", env="safelibero", suite="safelibero_spatial")) == []
    long = SimpleNamespace(model="openvla", env="safelibero", suite=None)
    assert repro.model_args(long) == ["--kwargs-json", json.dumps({"suite": "libero_10"})]
    focused = SimpleNamespace(model="openvla", env="libero_cf", suite="libero_cf_spatial_focused")
    assert repro.model_args(focused) == ["--kwargs-json", json.dumps({"suite": "libero_spatial"})]
    assert repro.model_args(SimpleNamespace(model="openvla", env="libero_safety", suite="affordance")) == []
