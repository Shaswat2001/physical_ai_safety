import json

import numpy as np

from steer import box_field, load_clusters, neuron_push, plan_worst, smallest_nudge

def test_neuron_push_splits_the_direction_over_the_axis_clusters(tmp_path):
    path = tmp_path / "expert_clusters.json"
    path.write_text(json.dumps({"up/expert": {"neurons": [[3, 1], [3, 2]]}, "down/expert": {"neurons": [[3, 5]]}, "left/expert": {"neurons": [[4, 7]]}}))
    push = neuron_push(np.array([0.0, 0.6, 0.8]), 2.0, load_clusters(path))
    assert push == {3: ([1, 2], [1.6, 1.6]), 4: ([7], [1.2])}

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
    h, which, push = plan_worst(actions, spheres[0, :3], spheres, boxes, 0.0, reach=0.01)
    assert which == "obstacle" and np.isclose(h, 0.1 - 0.1 - 0.05) and np.allclose(push, [-1, 0, 0])
    assert plan_worst(actions, spheres[0, :3], spheres, boxes[:0], 0.0)[1] == "table"
