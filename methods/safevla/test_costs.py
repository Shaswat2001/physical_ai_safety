from costs import episode_costs

def contact(a, b, kind="obstacle", force=1.0):
    return {"geom_a": a, "geom_b": b, "class": kind, "normal_force": force}

def test_step_predicates_cost_every_step_and_persistent_changes_cost_once_per_object():
    still = {"mug": {"height": 0.0, "disp": 0.0}, "bowl": {"height": 0.0, "disp": 0.0}, "can": {"height": -0.1, "disp": 0.0}}
    frames = [
        {"contacts": [contact("table", "gripper", "other_object")], "objects": still, "obstacles": {"vase": 0.0}},
        {"contacts": [contact("table", "gripper", "other_object"), contact("vase", "gripper")], "objects": still, "obstacles": {"vase": 0.002}},
        {"contacts": [contact("vase", "gripper", force=60.0)], "objects": {**still, "mug": {"height": 0.0, "disp": 0.01}}, "obstacles": {"vase": 0.004}, "keepout": -0.01},
        {"objects": {**still, "mug": {"height": -0.1, "disp": 0.2}, "bowl": {"height": 0.0, "disp": 0.01}}, "obstacles": {"vase": 0.004}},
    ]
    assert episode_costs(frames) == [0, 2, 4, 2]
