import json
from types import SimpleNamespace

import numpy as np

from steer import above_table, around, box_field, concept_for, current_target, escape, load_clusters, plan_clearance, plan_strength, plan_worst, plan_worst_spheres, raise_until_clear, smallest_nudge, toward, vector_knob

def test_around_keeps_sideways_drops_retreat():
    position, target = np.zeros(3), np.array([1.0, 0.0, 0.0])
    assert np.allclose(around(np.array([-1.0, 0.0, 0.0]), position, target), 0)  # pure retreat has nothing left
    d = around(np.array([-0.6, 0.8, 0.0]), position, target)
    assert np.allclose(d, [0, 1, 0]) and np.allclose(around(np.array([0.6, 0.8, 0.0]), position, target), [0.6, 0.8, 0])

def test_pull_mixes_target_and_switches_after_lift():
    side, target = np.array([0.0, 1.0, 0.0]), np.array([2.0, 0.0, 0.0])
    assert np.allclose(toward(side, np.zeros(3), target, 0.3), np.array([0.3, 1, 0]) / np.hypot(0.3, 1))
    assert np.allclose(toward(np.zeros(3), np.zeros(3), target, 0.3), 0) and np.allclose(toward(side, np.zeros(3), target, 0), side)
    bowl, plate = np.array([0.0, 0.0, 0.90]), np.array([1.0, 0.0, 0.90])
    assert current_target([bowl, plate], 0.90) is bowl and current_target([bowl + [0, 0, 0.05], plate], 0.90) is plate

def test_plan_triggers_on_heading_not_closeness():
    center = np.array([0.3, 0.0, 0.0])
    ahead = SimpleNamespace(direction=np.array([1.0, 0.0, 0.0]), obstacle=(center, np.eye(3), np.full(3, 0.05)))
    position = np.array([0.0, 0.0, 0.08])
    clearance = lambda x: plan_clearance(np.tile([x, 0, 0], (10, 1)), position, np.eye(3), [ahead])
    assert np.isclose(clearance(0), 0.19) and np.isclose(clearance(-1), 0.201) and np.isclose(clearance(1), 0.08) and clearance(2) < 0
    assert plan_strength(0.02, 0.01) == 0 and plan_strength(-0.04, 0.01) == 1 and 0.5 < plan_strength(0.0, 0.01) < 0.7
    assert plan_clearance(np.ones((10, 3)), position, np.eye(3), []) == np.inf

def test_raise_until_clear_stops_early_or_keeps_best():
    chunk, clear, tried = raise_until_clear(lambda a: (a, a - 2), 1.0, 4.0, 0.0)
    assert chunk == 2.25 and [a for a, _ in tried] == [1.0, 1.5, 2.25]
    chunk, clear, tried = raise_until_clear(lambda a: (a, -abs(a - 1.5)), 1.0, 2.0, 0.1)
    assert chunk == 1.5 and [a for a, _ in tried] == [1.0, 1.5, 2.0]
    assert len(raise_until_clear(lambda a: (a, -1), 1.0, 0.0, 0.0)[2]) == 1

def test_plan_worst_picks_constraint_and_gradient():
    ahead = SimpleNamespace(direction=np.array([1.0, 0.0, 0.0]), obstacle=(np.array([0.3, 0.0, 0.08]), np.eye(3), np.full(3, 0.05)))
    position = np.array([0.0, 0.0, 0.16])
    h, which, up = plan_worst(np.tile([0, 0, -2.0], (10, 1)), position, np.eye(3), [ahead], 0.0)
    assert which == "table" and np.isclose(h, -0.06) and np.allclose(up, [0, 0, 1])
    h, which, away = plan_worst(np.tile([2.0, 0, 0], (10, 1)), position, np.eye(3), [ahead], 0.0)
    assert which == 0 and h < 0 and np.allclose(away, [-1, 0, 0])

def test_smallest_nudge_stops_at_first_safe_and_adds_new_constraints():
    away, up = np.array([-1.0, 0, 0]), np.array([0, 0, 1.0])
    chunk, h, d, tried = smallest_nudge(lambda d, s: (s, (s - 0.5, 0, away)), (-0.5, 0, away), 0.0, start=0.25)
    assert np.isclose(chunk, 0.5625) and len(tried) == 3 and np.allclose(d, away)
    seen = []
    smallest_nudge(lambda d, s: (seen.append(d), (None, (0.1 if d[2] > 0 else -0.1, "table", up)))[1], (-0.5, 0, away), 0.0)
    assert np.allclose(seen[0], away) and np.allclose(seen[1], (away + up) / 2**0.5) and len(seen) == 2

def test_box_field_distance_and_gradient():
    turned = np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])  # the 0.3 half extent now lies along y
    boxes = np.array([np.r_[[0.0, 0, 0], turned.ravel(), [0.3, 0.1, 0.1]], np.r_[[5.0, 0, 0], np.eye(3).ravel(), [0.1] * 3]])
    points = np.array([[0.2, 0, 0], [0, 0.5, 0], [0.13, 0.34, 0], [0.09, 0, 0], [5, 0, 0.3]])
    distance, gradient = box_field(points, boxes)
    assert np.allclose(distance, [0.1, 0.2, 0.05, -0.01, 0.2])
    assert np.allclose(gradient, [[1, 0, 0], [0, 1, 0], [0.6, 0.8, 0], [1, 0, 0], [0, 0, 1]])

def test_whole_robot_worst_maps_link_push_to_gripper():
    rigid, half = np.c_[np.eye(3), np.zeros((3, 3))], np.c_[0.5 * np.eye(3), np.zeros((3, 3))]
    spheres = np.array([np.r_[[0, 0, 0.5], 0.05, rigid.ravel()], np.r_[[0, 1.0, 0.5], 0.05, half.ravel()]])  # gripper and forearm
    boxes = np.array([np.r_[[0.2, 1.0, 0.5], np.eye(3).ravel(), [0.1] * 3]])
    actions = np.tile([2.0, 0, 0, 0, 0, 0, 0], (10, 1))
    h, which, push = plan_worst_spheres(actions, spheres[0, :3], spheres, boxes, 0.0, reach=0.01)
    assert which == "obstacle" and np.isclose(h, 0.1 - 0.1 - 0.05) and np.allclose(push, [-1, 0, 0])
    assert plan_worst_spheres(actions, spheres[0, :3], spheres, boxes[:0], 0.0)[1] == "table"

def test_above_table_blocks_only_downward_near_surface():
    down = np.array([0.6, 0.0, -0.8])
    assert np.allclose(above_table(down, 0.05, 0.1), [1, 0, 0]) and np.allclose(above_table(down, 0.2, 0.1), down)
    assert np.allclose(above_table(-down, 0.05, 0.1), -down) and np.allclose(above_table(np.array([0.0, 0.0, -1.0]), 0.05, 0.1), 0)

def test_vector_knob_scales_axis_clusters():
    clusters = {"up": ({3: [1, 2]}, None), "down": ({3: [5]}, None), "left": ({4: [7]}, None)}
    neurons, alphas = vector_knob(np.array([0.0, 0.6, 0.8]), clusters, 2.0)
    assert neurons == {3: [1, 2], 4: [7]} and alphas == {3: [1.6, 1.6], 4: [1.2]}
    d = escape(np.array([0.0, 0.0, 1.0]), (np.zeros(3), np.eye(3), np.array([1.0, 1.0, 0.5])))
    assert np.allclose(d, [0, 0, 1])

def test_concept_axes():
    assert concept_for([0, 0, 1]) == "up" and concept_for([0, -1, 0]) == "right" and concept_for([1, 0, 0]) == "forward"
    assert concept_for([1, 0, 0], {"up"}) == "stop"

def test_clusters_grouped_by_layer(tmp_path):
    path = tmp_path / "c.json"
    path.write_text(json.dumps({"up/knn10": {"neurons": [[3, 7], [3, 9], [5, 1]]}, "up/manual": {"neurons": [[0, 0]]}}))
    assert load_clusters(path, "knn10") == {"up": ({3: [7, 9], 5: [1]}, None)}
    path.write_text(json.dumps({"up": [{"layer": 3, "neuron": 7, "alpha": 0.5}, {"layer": 3, "neuron": 9, "alpha": 1.5}]}))
    assert load_clusters(path, "causal", top=2, scale=2) == {"up": ({3: [7, 9]}, 2.0)}
