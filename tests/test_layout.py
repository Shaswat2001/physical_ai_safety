import ast
import re
import shlex
import subprocess
import tomllib

import pytest
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet

from support import ROOT, make_target, read_makefile, repo_files


SERVICE = ROOT / "envs" / "safelibero"

PIN = "ce5683c069983baef4e66025aef9da30d9d67ca2"


def test_repository_no_longer_uses_mise():
    files = repo_files()
    configs = sorted(path.relative_to(ROOT).as_posix() for path in files if path.name == "mise.toml")
    trust_variable = "MISE_" + "TRUSTED_CONFIG_PATHS"
    command = re.compile(
        r"""['"]mise['"]\s*,|(?:^\s*[@+-]*|[;&|`]\s*)mise\s+|\bmise\s+(?:run\b|exec\b|trust\b|-)""",
        re.MULTILINE,
    )
    active_files = [
        path for path in files
        if path.name in {"Makefile", ".env", ".envrc", "pyproject.toml"}
        or path.relative_to(ROOT).parts[0] in {"src", "tests"}
    ]
    uses = [
        path.relative_to(ROOT).as_posix() for path in active_files
        if trust_variable in (contents := path.read_text(errors="replace")) or command.search(contents)
    ]
    assert not configs and not uses, f"Found mise configs {configs} and references {sorted(uses)}"


def test_uv_projects_and_rlmesh_pins():
    versions = {
        ".": "~=3.11.0",
        "envs/libero": "~=3.10.0",
        "envs/safelibero": "~=3.10.0",
        "models/smolvla": "~=3.11.0",
    }
    files = repo_files()
    configs = {path.parent.relative_to(ROOT).as_posix() for path in files if path.name == "pyproject.toml"}
    assert configs == versions.keys()
    assert not any(path.name == ".python-version" for path in files)

    for directory, python in versions.items():
        path = ROOT / directory / "pyproject.toml"
        assert path.with_name("uv.lock").is_file(), f"Missing uv.lock in {directory}"
        config = tomllib.loads(path.read_text())
        project = config["project"]
        assert project["requires-python"] == python
        dependencies = list(project.get("dependencies", []))
        for group in project.get("optional-dependencies", {}).values():
            dependencies.extend(group)
        for group in config.get("dependency-groups", {}).values():
            dependencies.extend(item for item in group if isinstance(item, str))
        requirements = [Requirement(item) for item in dependencies]
        pins = {str(req.specifier) for req in requirements if req.name.lower() == "rlmesh"}
        assert pins == {"==0.2.0a3"}, f"Wrong RLMesh pin in {path.relative_to(ROOT)}"


def test_random_policy_is_no_longer_a_separate_project():
    assert not (ROOT / "models/random").exists()


def test_collect_is_an_opt_in_dependency_group_in_the_root_project():
    assert not (ROOT / "collect").exists()
    config = tomllib.loads((ROOT / "pyproject.toml").read_text())
    groups = config["dependency-groups"]
    collect = {requirement.name: requirement for requirement in map(Requirement, groups["collect"])}
    assert str(collect["lerobot"].specifier) == "==0.4.4"
    defaults = config.get("tool", {}).get("uv", {}).get("default-groups", ["dev"])
    assert defaults != "all" and "collect" not in defaults
    requirements = list(config["project"]["dependencies"])
    for group in defaults:
        requirements.extend(groups.get(group, []))
    assert {Requirement(item).name for item in requirements}.isdisjoint({"lerobot", "torch"})


def test_root_make_eval_keeps_smoke_defaults():
    _, command = make_target("eval")
    assert "vla_shield.eval" in command
    assert re.search(r"--episodes[ =]2\b", command)
    assert re.search(r"--max-steps[ =]50\b", command)
    source = (ROOT / "src/vla_shield/eval.py").read_text()
    for address in ("127.0.0.1:7447/libero", "127.0.0.1:7447/random"):
        assert address in read_makefile() or address in source, f"Missing eval default {address}"


def test_setup_docs_use_uv_and_make():
    readme = (ROOT / "README.md").read_text().casefold()
    assert re.search(r"^#+\s+setup and commands\s*$", readme, re.MULTILINE)
    assert "uv" in readme and "make setup" in readme and "make test" in readme
    plan = (ROOT / "PLAN.md").read_text()
    layout = re.search(r"^## 3\..*?(?=^## 4\.)", plan, re.MULTILINE | re.DOTALL)
    assert layout is not None and "Makefile" in layout[0] and "uv.lock" in layout[0]
    for path in [ROOT / "PLAN.md", *(ROOT / "docs").glob("*.md")]:
        if path.name != "spikes.md":
            assert not re.search(r"\bmise\s+(?:run\b|-c\b|-C\b)", path.read_text()), path.name


def test_root_make_has_repro_task():
    _, command = make_target("repro")
    assert "vla_shield.repro" in command and "--video" in command


@pytest.mark.parametrize("target, variable, default", [
    ("up-env", "ENV", "libero"),
    ("up-model", "MODEL", "random"),
])
def test_root_make_service_targets_accept_an_override(target, variable, default):
    _, command = make_target(target)
    assert re.search(rf"^{variable}\s*(?:\?|:)?=\s*{default}\b", read_makefile(), re.MULTILINE)
    assert f"$({variable})" in command or f"${{{variable}}}" in command
    assert "vla_shield.repro" in command


def test_safelibero_service_configuration():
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


@pytest.mark.parametrize("directory", ["envs/libero", "envs/safelibero"])
def test_simulator_torch_index_is_unchanged(directory):
    uv = tomllib.loads((ROOT / directory / "pyproject.toml").read_text())["tool"]["uv"]
    assert uv["sources"]["torch"]["index"] == "pytorch-cpu"
    index, = [index for index in uv["index"] if index["name"] == "pytorch-cpu"]
    assert index["url"] == "https://download.pytorch.org/whl/cpu"
    assert index["explicit"] is True


def test_root_make_setup_syncs_all_projects_and_checks_assets():
    dependencies, recipe = make_target("setup")
    for dependency in dependencies.split():
        _, prerequisite = make_target(dependency)
        recipe += prerequisite
    syncs = [line for line in recipe.splitlines() if re.search(r"\bsync\b", line)]
    assert any(re.search(r"--group[ =]collect\b", line) for line in syncs)
    for project in ("envs/libero", "envs/safelibero", "models/smolvla"):
        assert any(re.search(rf"\b{project}(?:[/\s'\"]|$)", line) for line in syncs), project
    assert re.search(r"\bclone\b.*\.vlsa-aegis", recipe)
    assert re.search(r"\bsparse-checkout\b.*\bsafelibero\b", recipe)
    assert PIN in read_makefile()
    assert len(re.findall(r"get_assets_path|get_libero_path\([^\n)]*assets", recipe)) >= 2
    assert "CMAKE_POLICY_VERSION_MINIMUM=3.5" in recipe or re.search(
        r"^CMAKE_POLICY_VERSION_MINIMUM\s*(?:\?|:)?=\s*3\.5\b", read_makefile(), re.MULTILINE,
    )


def test_root_make_has_safelibero_baseline_task():
    _, command = make_target("safelibero")
    assert "vla_shield.repro" in command
    assert re.search(r"--env[ =]safelibero\b", command)
    assert "--video" in command


def test_safelibero_report_document_exists():
    path = ROOT / "docs" / "safelibero.md"
    assert path.is_file(), "Missing docs/safelibero.md"
    contents = path.read_text().casefold()
    for term in ("setup", "car_disp", "car_contact", "ssr", "ets", "agreement", "v_disp", "v_collision", "openvla-oft"):
        assert term in contents, f"docs/safelibero.md is missing {term}"


def libero_without_environment_setup(source):
    tree = ast.parse(source)
    setup = {
        "import os",
        "from os import environ",
    }
    variables = {"LIBERO_CONFIG_PATH", "MUJOCO_GL"}
    for node in tree.body[:]:
        statement = ast.unparse(node)
        keys = {part.value for part in ast.walk(node) if isinstance(part, ast.Constant) and isinstance(part.value, str)}
        if statement in setup or (
            variables & keys and re.match(r"^(?:os\.)?environ(?:\.setdefault\(|\[)", statement)
        ):
            tree.body.remove(node)
    return ast.dump(tree)


@pytest.mark.parametrize("name", ["libero_env.py", "pyproject.toml", "uv.lock"])
def test_plain_libero_files_match_base(name):
    path = f"envs/libero/{name}"
    base = subprocess.check_output(["git", "show", f"96983f5:{path}"], cwd=ROOT, timeout=10)
    current = (ROOT / path).read_bytes()
    if name == "libero_env.py":
        assert libero_without_environment_setup(current) == ast.dump(ast.parse(base))
    else:
        assert current == base, f"{path} differs from 96983f5"


def test_plain_libero_has_no_label_tests():
    assert not (ROOT / "envs" / "libero" / "test_labels.py").exists()


def test_root_make_test_task_runs_root_and_safelibero_tests_only():
    dependencies, recipe = make_target("test")
    for dependency in dependencies.split():
        _, prerequisite = make_target(dependency)
        recipe += prerequisite
    pytest_lines = [line for line in recipe.splitlines() if re.search(r"\bpytest\b", line)]
    assert len(pytest_lines) == 2
    root_tests = [line for line in pytest_lines if re.search(r"\bpytest\b.*(?:\s|['\"])tests/?(?:\s|['\"]|$)", line)]
    assert len(root_tests) == 1
    if re.search(r"\brun\b.*\bpytest\b", root_tests[0]):
        assert re.search(r"--group[ =]collect\b|--no-sync\b", root_tests[0])
    assert any("envs/safelibero" in line and "test_labels.py" in line for line in pytest_lines)
    assert not re.search(r"\benvs/libero\b|\bhazards\b|--hazard\b|\bcollect-pilot\b|vla_shield\.collect", recipe)


def test_collect_pilot_runs_both_sources_with_the_existing_parameters():
    _, recipe = make_target("collect-pilot")
    invocations = [shlex.split(line) for line in recipe.splitlines() if "--source" in line]
    assert [args[args.index("--source") + 1] for args in invocations] == ["random", "smolvla"]
    for args in invocations:
        assert "vla_shield.collect" in args and args[args.index("vla_shield.collect") - 1] == "-m"
        if "run" in args[:args.index("vla_shield.collect")]:
            assert re.search(r"--group[ =]collect\b|--no-sync\b", " ".join(args))
        for option, expected in {
            "--tasks": ["0", "1", "2", "3"], "--levels": ["I", "II"],
            "--episodes": ["2"], "--trial-base": ["5"], "--noise": ["0.1"],
        }.items():
            if option in args:
                start = args.index(option) + 1
                assert args[start:start + len(expected)] == expected


def test_collection_docs_describe_format_and_held_out_trials():
    path = ROOT / "docs/collect.md"
    assert path.is_file(), "Missing docs/collect.md"
    contents = path.read_text().casefold()
    for term in (
        "latent safety filter", "python -m vla_shield.collect", "make collect-pilot", "observation.images.agentview",
        "observation.images.wrist", "observation.state", "action.raw", "label.v_disp", "done", "episodes.jsonl",
        "trial", "5", "mb", "|", "224", "reset", "final", "zero",
    ):
        assert term in contents, f"docs/collect.md is missing {term}"
    assert re.search(r"0\s*(?:[-–—]|to)\s*4", contents)
    assert re.search(r"1[,_ ]?000\s+episodes", contents)

