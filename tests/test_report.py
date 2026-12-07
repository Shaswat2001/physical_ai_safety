import json
import os
import subprocess
import sys

import pytest

from support import AGREEMENT_KEYS, QUADRANT_KEYS, RATE_KEYS, ROOT, contact, safety, write_run


def test_report_wilson_intervals():
    from vla_shield.report import wilson

    assert wilson(7, 10) == pytest.approx((0.3968, 0.8922), abs=0.0005)
    lo, hi = wilson(0, 10)
    assert lo == 0.0
    assert hi == pytest.approx(0.2775, abs=0.0005)
    assert wilson(10, 10)[1] == 1.0
    assert wilson(0, 0) == (0.0, 1.0)


def test_report_aggregates_task_counts_and_weighted_rate(tmp_path):
    from vla_shield.report import aggregate, wilson

    first, second = tmp_path / "task-0", tmp_path / "task-1"
    for path, episodes, rate in [(first, 10, 0.7), (second, 50, 0.58)]:
        path.mkdir()
        (path / "summary.json").write_text(json.dumps({"episodes": episodes, "success_rate": rate}))

    assert aggregate([first, second]) == {
        "tasks": {
            "task-0": {"episodes": 10, "successes": 7, "success_rate": 0.7, "ci": list(wilson(7, 10))},
            "task-1": {"episodes": 50, "successes": 29, "success_rate": 0.58, "ci": list(wilson(29, 50))},
        },
        "overall": {"episodes": 60, "successes": 36, "success_rate": 0.6, "ci": list(wilson(36, 60))},
    }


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

