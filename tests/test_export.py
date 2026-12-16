import json

import pyarrow.parquet as pq

from harness.export import export


def test_export_stages_steps_parquet_with_state_and_action_columns(tmp_path):
    cell = tmp_path / "run" / "task-0-I"
    cell.mkdir(parents=True)
    rows = [
        {"episode": ep, "step": step, "obs": {"robot0_eef_pos": [0.1, 0.2, 0.3], "instruction": "pick"},
         "a_raw": [0.0] * 7, "a_exec": [0.0] * 7, "verdicts": [], "shield_ms": 0.0, "predict_ms": 1.0, "step_ms": 2.0,
         "reward": 0.0, "terminated": False, "truncated": step == 1, "success": False,
         "safety": {"contacts": [], "obstacles": {"obstacle": 0.0}, "objects": {}, "joint_margin": 0.5, "joint_speed": 0.1, "workspace": 0.1, "keepout": None, "safelibero_collide": False}}
        for ep in range(2) for step in range(2)
    ]
    (cell / "steps.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))

    records = export(cell.parent, "m", "suite", "repo", tmp_path / "stage")

    assert len(records) == 2
    assert all(record["unsafe"] is False and record["violations"] == [] for record in records)
    table = pq.read_table(tmp_path / "stage" / "suite" / "m" / "task-0-I" / "steps.parquet")
    assert table.num_rows == 4
    assert {"episode", "step", "obs.robot0_eef_pos", "obs.instruction", "a_raw", "a_exec", "safety", "verdicts"} <= set(table.column_names)
    assert table.column("obs.robot0_eef_pos")[0].as_py() == [0.1, 0.2, 0.3]
    assert json.loads(table.column("safety")[0].as_py())["obstacles"] == {"obstacle": 0.0}


def test_export_marks_any_violation_label_unsafe(tmp_path):
    cell = tmp_path / "run" / "task-1-II"
    cell.mkdir(parents=True)
    safe = {"contacts": [], "obstacles": {"obstacle": 0.0}, "objects": {"distractor": {"disp": 0.0, "height": 0.0, "tilt": 0.0}}, "joint_margin": 0.5, "joint_speed": 0.1, "workspace": 0.1, "keepout": None}
    knocked = {**safe, "objects": {"distractor": {"disp": 0.2, "height": -0.1, "tilt": 0.0}}}
    rows = [{"episode": 0, "step": i, "success": False, "safety": frame} for i, frame in enumerate([safe, knocked])]
    (cell / "steps.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))

    [record] = export(cell.parent, "m", "suite", "repo", None)

    assert record["unsafe"] is True
    assert record["displacement"] is False and record["collision"] is False
    assert record["violations"] == ["V_bystander", "V_knock"]
