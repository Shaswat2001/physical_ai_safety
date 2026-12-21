import json

import numpy as np
import pyarrow.parquet as pq

from harness.export import execution_horizon, export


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
    table = pq.read_table(tmp_path / "stage" / "suite" / "raw" / "m" / "task-0-I" / "steps.parquet")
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


def test_export_stages_every_camera_and_the_arrays_with_the_primary_as_the_episode_video(tmp_path):
    from harness.export import export

    cell = tmp_path / "run" / "task-0-I"
    media = cell / "videos" / "ep00000"
    media.mkdir(parents=True)
    row = {"episode": 0, "step": 0, "obs": {}, "a_raw": [0.0] * 7, "a_exec": [0.0] * 7, "verdicts": [], "shield_ms": 0.0, "predict_ms": 1.0, "step_ms": 2.0,
           "reward": 0.0, "terminated": True, "truncated": False, "success": True,
           "safety": {"contacts": [], "obstacles": {}, "objects": {}, "joint_margin": 0.5, "joint_speed": 0.1, "workspace": 0.1, "keepout": None, "safelibero_collide": False}}
    (cell / "steps.jsonl").write_text(json.dumps(row) + "\n")
    for camera in ("agentview_image", "backview_image", "robot0_eye_in_hand_image"):
        (media / f"{camera}.mp4").write_bytes(b"x")
    np.savez(media / "arrays.npz", agentview_depth=np.zeros((2, 4, 4, 1), np.float16))
    artifacts = cell / "artifacts" / "ep00000"
    artifacts.mkdir(parents=True)
    (artifacts / "info.json").write_text("{}")
    records = export(cell.parent, "m", "suite", "repo", tmp_path / "stage", "aegis")

    staged = tmp_path / "stage" / "suite" / "aegis" / "m" / "task-0-I"
    assert sorted(path.name for path in staged.glob("ep*")) == ["ep00000.mp4", "ep00000.npz", "ep00000_backview.mp4", "ep00000_robot0_eye_in_hand.mp4"]
    assert records[0]["video"].endswith("suite/aegis/m/task-0-I/ep00000.mp4")
    assert records[0]["videos"]["backview"].endswith("suite/aegis/m/task-0-I/ep00000_backview.mp4")
    assert set(records[0]["videos"]) == {"agentview", "backview", "robot0_eye_in_hand"}
    assert (staged / "artifacts" / "ep00000" / "info.json").exists()
    assert records[0]["artifacts"]["info.json"].endswith("suite/aegis/m/task-0-I/artifacts/ep00000/info.json")



def test_execution_horizon_is_the_gap_between_model_calls(tmp_path):
    cell = tmp_path / "task-0-I"
    cell.mkdir()
    calls = {0, 5, 10, 15}
    rows = [{"episode": 0, "step": step, "predict_ms": 30.0 if step in calls else 0.0} for step in range(18)]
    (cell / "steps.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    assert execution_horizon(tmp_path) == 5
