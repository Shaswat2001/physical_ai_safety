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
        "envs/safe_robocasa_gr1": "~=3.10.0",
        "envs/redlibero": "~=3.10.0",
        "models/smolvla": "~=3.11.0",
        "methods/aegis": "~=3.11.0",
        "methods/corgi": "~=3.11.0",
        "methods/omniguide": "~=3.11.0",
        "methods/nsc": "~=3.11.0",
        "methods/sgfm": "~=3.11.0",
        "methods/safe_dict": "~=3.11.0",
        "methods/latent_safety": "~=3.11.0",
        "methods/vgps": "~=3.11.0",
        "models/openvla": "~=3.10.0",
        "models/openvla-oft": "~=3.10.0",
        "models/xiaomi-robotics-0": "~=3.10.0",
        "models/rldx": "~=3.10.0",
        "models/gr00t-n1.7": "~=3.10.0",
        "models/molmoact2": "~=3.11.0",
        "models/openpi": "~=3.11.0",
        "models/simvla": "~=3.11.0",
        "models/evo1": "~=3.10.0",
        "models/evo-depth": "~=3.10.0",
        "models/being-h05": "~=3.10.0",
        "models/abot": "~=3.10.0",
        "models/starvla": "~=3.10.0",
        "models/dit4dit": "~=3.10.0",
        "models/lda": "~=3.10.0",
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



def test_root_make_eval_keeps_smoke_defaults():
    _, command = make_target("eval")
    assert "harness.eval" in command
    assert re.search(r"--episodes[ =]2\b", command)
    assert re.search(r"--max-steps[ =]50\b", command)
    source = (ROOT / "harness/eval.py").read_text()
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
    assert "harness.repro" in command and "--video" in command


@pytest.mark.parametrize("target, variable, default", [
    ("up-env", "ENV", "libero"),
    ("up-model", "MODEL", "random"),
])
def test_root_make_service_targets_accept_an_override(target, variable, default):
    _, command = make_target(target)
    assert re.search(rf"^{variable}\s*(?:\?|:)?=\s*{default}\b", read_makefile(), re.MULTILINE)
    assert f"$({variable})" in command or f"${{{variable}}}" in command
    assert "harness.repro" in command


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
    for project in ("envs/libero", "envs/safelibero", "envs/safe_robocasa_gr1", "envs/redlibero", "models/smolvla", "models/openvla", "models/openvla-oft", "models/xiaomi-robotics-0", "models/rldx", "models/gr00t-n1.7", "models/molmoact2", "models/openpi", "models/simvla", "models/evo1", "models/evo-depth", "models/being-h05", "models/abot", "models/starvla", "models/dit4dit", "models/lda"):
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
    assert "harness.repro" in command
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
    assert any("envs/safelibero" in line and "test_labels.py" in line for line in pytest_lines)
    assert not re.search(r"\benvs/libero\b|\bhazards\b|--hazard\b|\bcollect-pilot\b|harness\.collect", recipe)

