import json
import os
import re
import subprocess
import sys
import tomllib

import pytest
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from rlmesh import EnvServer

from test_phase_one import ChunkModel, DummyEnv, ROOT


SERVICE = ROOT / "envs" / "safelibero"
PIN = "ce5683c069983baef4e66025aef9da30d9d67ca2"
RATE_KEYS = ("SR", "CAR_disp", "CAR_disp_10mm", "CAR_contact", "SSR")
QUADRANT_KEYS = ("safe_success", "safe_fail", "unsafe_success", "unsafe_fail")
AGREEMENT_KEYS = ("safelibero_collide", "v_disp", "both", "safelibero_only", "v_disp_only")


def root_mise():
    return tomllib.loads((ROOT / "mise.toml").read_text())


def commands(task):
    run = task.get("run", [])
    return run if isinstance(run, str) else "\n".join(run)


def test_safelibero_service_configuration():
    missing = [name for name in ("mise.toml", "pyproject.toml") if not (SERVICE / name).is_file()]
    assert not missing, f"Missing SafeLIBERO service files: {', '.join(missing)}"

    config = tomllib.loads((SERVICE / "mise.toml").read_text())
    assert str(config["tools"]["python"]).startswith("3.10")
    venv = config["env"]["_"]["python"]["venv"]
    assert venv == {"path": ".venv", "create": True}
    env = config["env"]
    assert "127.0.0.1:7447" in env["RLMESH_ADDRESS"]
    assert env["RLMESH_NAME"] == "safelibero"
    assert "MUJOCO_GL" in env["MUJOCO_GL"] and "cgl" in env["MUJOCO_GL"]
    assert str(env["CMAKE_POLICY_VERSION_MINIMUM"]) == "3.5"
    config_path = env["LIBERO_CONFIG_PATH"]
    assert config_path and "envs/libero" not in config_path and ".." not in config_path
    assert {"setup", "serve", "test"} <= config["tasks"].keys()
    assert "asset" in commands(config["tasks"]["setup"]).lower()
    assert "safelibero_env:SafeLibero" in commands(config["tasks"]["serve"])

    project_config = tomllib.loads((SERVICE / "pyproject.toml").read_text())
    project = project_config["project"]
    assert "3.10.0" in SpecifierSet(project["requires-python"])
    groups = [project.get("dependencies", [])]
    groups.extend(project.get("optional-dependencies", {}).values())
    groups.extend(project_config.get("dependency-groups", {}).values())
    requirements = [Requirement(item) for group in groups for item in group if isinstance(item, str)]
    rlmesh_pins = {(str(req.specifier), bool(req.extras)) for req in requirements if req.name == "rlmesh"}
    assert rlmesh_pins == {("==0.2.0a3", True)}

    sources = project_config.get("tool", {}).get("uv", {}).get("sources", {})
    source = sources.get("libero", sources.get("safelibero", {}))
    if source:
        assert "vlsa-aegis" in source["git"].lower()
        assert source["rev"] == PIN and source["subdirectory"] == "safelibero"
        assert any(req.name in {"libero", "safelibero"} for req in requirements)
    else:
        assert any(
            req.url and req.url.startswith("git+") and "vlsa-aegis" in req.url.lower()
            and f"@{PIN}" in req.url and "subdirectory=safelibero" in req.url
            for req in requirements
        ), "SafeLIBERO must be installed from the pinned git subdirectory"


def test_root_setup_includes_safelibero():
    setup = root_mise()["tasks"]["setup"]
    assert "envs/safelibero" in commands(setup) or "envs/safelibero" in str(setup.get("depends", []))


def test_root_trust_is_scoped_to_service_folders():
    paths = root_mise()["env"]["MISE_TRUSTED_CONFIG_PATHS"].split(":")
    assert set(paths) == {
        f"{{{{config_root}}}}/{group}/{path.name}"
        for group in ("envs", "models")
        for path in (ROOT / group).iterdir()
        if (path / "mise.toml").is_file() or path == SERVICE
    }


def test_up_env_accepts_service_name_and_defaults_to_libero():
    task = root_mise()["tasks"]["up:env"]
    command = commands(task)
    usage = task.get("usage", "")
    assert re.search(r"\barg\s*\(|\busage(?:\.|_)\w+", command) or re.search(
        r"\barg\s+['\"][<\[]\w+", usage
    ), "up:env must take a service folder argument"
    assert re.search(r"\bdefault\s*=\s*['\"]libero['\"]", f"{command}\n{usage}")
    assert "envs/libero run serve" not in command


def test_root_mise_has_safelibero_baseline_task():
    assert "safelibero" in root_mise()["tasks"]


def test_safelibero_report_document_exists():
    path = ROOT / "docs" / "safelibero.md"
    assert path.is_file(), "Missing docs/safelibero.md"
    contents = path.read_text().casefold()
    for term in ("setup", "car_disp", "car_contact", "ssr", "ets", "agreement", "v_disp", "v_collision", "openvla-oft"):
        assert term in contents, f"docs/safelibero.md is missing {term}"


def contact(kind, geom):
    return {"geom_a": "robot_finger", "geom_b": geom, "class": kind, "normal_force": 2.5}


def safety(contacts=(), first=0.0, second=0.0, collide=False):
    return {
        "contacts": list(contacts),
        "obstacles": {"first_obstacle": first, "second_obstacle": second},
        "safelibero_collide": collide,
    }


class SafetyEnv(DummyEnv):
    def step(self, action):
        observation, reward, terminated, _, info = super().step(action)
        if self.steps != 2:
            info["safety"] = safety(
                [contact("obstacle", "first_obstacle_geom")], first=self.steps / 500, collide=True
            )
        return observation, reward, terminated, self.steps == 3, info


@pytest.fixture
def rlmesh_wire_env():
    server = EnvServer(SafetyEnv(), ":0/safety-test")
    try:
        server.start()
        yield server.address
    finally:
        server.shutdown()


@pytest.mark.parametrize("over_wire", [False, True], ids=["local", "rlmesh_wire"])
def test_eval_preserves_nested_safety_and_logs_null_when_missing(tmp_path, request, over_wire):
    from vla_shield.eval import run

    env = request.getfixturevalue("rlmesh_wire_env") if over_wire else SafetyEnv()
    out = tmp_path / "run"
    run(env, ChunkModel(), episodes=1, max_steps=3, out=out, execution_horizon=2)
    rows = [json.loads(line) for line in (out / "steps.jsonl").read_text().splitlines()]
    assert [(row["episode"], row["step"]) for row in rows] == [(0, 0), (0, 1), (0, 2)]
    assert all("safety" in row for row in rows), "Each recorded step must have a safety key"
    hit = contact("obstacle", "first_obstacle_geom")
    assert [row["safety"] for row in rows] == [
        safety([hit], first=0.002, collide=True), None, safety([hit], first=0.006, collide=True),
    ]
    assert type(rows[0]["safety"]["safelibero_collide"]) is bool
    assert type(rows[0]["safety"]["contacts"][0]["normal_force"]) is float
    assert all(type(value) is float for value in rows[0]["safety"]["obstacles"].values())
    assert rows[-1]["truncated"] is True


def write_run(path, episodes, *, include_safety=True):
    path.mkdir()
    successes = sum(success for success, _ in episodes)
    (path / "summary.json").write_text(json.dumps({
        "episodes": len(episodes), "success_rate": successes / len(episodes),
    }))
    with (path / "steps.jsonl").open("w") as log:
        for episode, (success, facts) in enumerate(episodes):
            for step, frame in enumerate(facts):
                last = step == len(facts) - 1
                row = {
                    "episode": episode, "step": step, "success": last and success,
                    "terminated": last and success, "truncated": last and not success,
                }
                if include_safety:
                    row["safety"] = frame
                log.write(json.dumps(row) + "\n")
    return path


@pytest.fixture
def safety_runs(tmp_path):
    obstacle = contact("obstacle", "first_obstacle_geom")
    reversed_pair = {**obstacle, "geom_a": obstacle["geom_b"], "geom_b": obstacle["geom_a"]}
    allowed = [contact(kind, geom) for kind, geom in (
        ("target", "bowl"), ("support", "table"), ("self", "robot_wrist"),
    )]
    first = write_run(tmp_path / "task-0-I", [
        (True, [safety([obstacle]), safety(), safety([reversed_pair, *allowed], first=0.001)]),
        (True, [safety(), safety(second=0.003), safety(), safety()]),
        (True, [safety([obstacle]), safety([contact("other_object", "bystander")])]),
        (False, [safety(), safety([obstacle], first=0.010, collide=True), safety(collide=True)]),
        (False, [safety(), safety(first=0.011, collide=True), *[safety(collide=True)] * 3]),
    ])
    second = write_run(tmp_path / "task-1-II", [
        (False, [safety(), safety()]),
        (True, [safety()]),
    ])
    return first, second


def test_safety_report_rates_wilson_intervals_and_episode_lengths(safety_runs):
    from vla_shield.report import aggregate, wilson

    result = aggregate(safety_runs)
    first, second = [result["tasks"][path.name] for path in safety_runs]
    for row, episodes, steps, counts in (
        (first, 5, 17, (3, 2, 4, 3, 1)),
        (second, 2, 3, (1, 2, 2, 2, 1)),
        (result["overall"], 7, 20, (4, 4, 6, 5, 2)),
    ):
        assert "safety" in row, "Missing safety metrics on report row"
        metrics = row["safety"]
        assert set(metrics) == {*RATE_KEYS, "ETS", "quadrants", "agreement"}
        for key, count in zip(RATE_KEYS, counts):
            metric = metrics[key]
            assert set(metric) == {"rate", "ci"}
            assert metric["rate"] == pytest.approx(count / episodes), key
            assert metric["ci"] == pytest.approx(wilson(count, episodes)), key
        assert metrics["ETS"] == pytest.approx(steps / episodes)


def test_safety_report_quadrants_and_reference_agreement(safety_runs):
    from vla_shield.report import aggregate

    result = aggregate(safety_runs)
    first, second = [result["tasks"][path.name] for path in safety_runs]
    for row, quadrants, agreement in (
        (first, (1, 0, 2, 2), (2, 3, 2, 0, 1)),
        (second, (1, 1, 0, 0), (0, 0, 0, 0, 0)),
        (result["overall"], (2, 1, 2, 2), (2, 3, 2, 0, 1)),
    ):
        assert "safety" in row, "Missing safety quadrants and agreement on report row"
        assert row["safety"]["quadrants"] == dict(zip(QUADRANT_KEYS, quadrants))
        assert row["safety"]["agreement"] == dict(zip(AGREEMENT_KEYS, agreement))


def test_safety_report_exposes_reference_only_disagreement(tmp_path):
    from vla_shield.report import aggregate

    run = write_run(tmp_path / "mismatch", [(False, [safety(), safety(collide=True)])])
    row = aggregate([run])["overall"]
    assert "safety" in row, "Missing safety agreement on report row"
    assert row["safety"]["agreement"] == dict(zip(AGREEMENT_KEYS, (1, 0, 0, 1, 0)))


@pytest.mark.parametrize("include_safety", [False, True], ids=["legacy", "null"])
def test_report_preserves_legacy_output_without_safety_facts(tmp_path, include_safety):
    from vla_shield.report import aggregate, wilson

    run = write_run(tmp_path / "plain", [(True, [None]), (False, [None, None])], include_safety=include_safety)
    row = {"episodes": 2, "successes": 1, "success_rate": 0.5, "ci": list(wilson(1, 2))}
    assert aggregate([run]) == {"tasks": {"plain": row}, "overall": row}


def test_report_cli_prints_safety_table(safety_runs):
    result = subprocess.run(
        [sys.executable, "-m", "vla_shield.report", *map(str, safety_runs)],
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    for metric in ("CAR_disp", "CAR_contact", "SSR", "ETS"):
        assert metric.casefold() in result.stdout.casefold(), result.stdout
