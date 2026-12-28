import json

import numpy as np

from motion import fit, forecast
from perception import Scene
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

def test_smallest_nudge_remembers_every_surface_by_its_direction():
    left, up, tilted = np.array([0, 1.0, 0]), np.array([0, 0, 1.0]), np.array([0, 0.96, 0.28])
    def pushes(*surfaces):  # the surface found closest after each push, all called the same
        seen, surfaces = [], iter(surfaces)
        smallest_nudge(lambda d, s: (seen.append(d), (None, (-0.1, "obstacle", next(surfaces))))[1], (-0.5, "obstacle", left), 0.0, start=1.0, cap=2.25)
        return seen
    assert np.allclose(pushes(up, left, left)[1:], [(left + up) / 2**0.5] * 2)
    assert np.allclose(pushes(tilted, left, left)[1], tilted)  # the same surface, seen a little differently
    assert len(pushes(-left, left, left)) == 1  # squeezed from both sides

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
    moves, field = np.outer(np.arange(1, 11), [0.02, 0, 0, 0, 0, 0]), lambda points: box_field(points, boxes)
    h, which, push = plan_worst(moves, spheres[0, :3], spheres, field, 0.01, 0.0)
    assert which == "obstacle" and np.isclose(h, -0.05) and np.allclose(push, [-1, 0, 0])
    assert plan_worst(moves, spheres[0, :3], spheres, lambda points: box_field(points, boxes[:0]), 0.01, 0.0)[1] == "table"

def test_sphere_inside_the_margin_may_leave_but_not_approach():
    sphere = np.array([np.r_[[0, 0, 0.155], 0.05, np.c_[np.eye(3), np.zeros((3, 3))].ravel()]])  # 0.5 cm above the box
    field = lambda points: box_field(points, np.array([np.r_[[0, 0, 0], np.eye(3).ravel(), [0.1] * 3]]))
    plan = lambda z: plan_worst(np.outer(np.arange(1, 11), [0, 0, 0.011 * z, 0, 0, 0]), sphere[0, :3], sphere, field, 0.01)[0]
    assert plan(0.1) >= 0.01 and np.isclose(plan(0.0), 0.01) and plan(-0.1) < 0.01

def test_deeper_plans_score_worse_even_past_a_thin_surface():
    sphere = np.array([np.r_[[0, 0, 0.5], 0.02, np.c_[np.eye(3), np.zeros((3, 3))].ravel()]])
    field = lambda points: box_field(points, np.array([np.r_[[0.1, 0, 0.5], np.eye(3).ravel(), [0.005, 0.2, 0.2]]]))  # a standing book
    plan = lambda x: plan_worst(np.outer(np.arange(1, 21) / 20, [x, 0, 0, 0, 0, 0]), sphere[0, :3], sphere, field, 0.01)
    values = [plan(x)[0] for x in (0.05, 0.12, 0.2, 0.4)]
    assert values[0] > 0 > values[1] > values[2] > values[3] and plan(0.4)[2][0] < -0.9

def test_motion_model_recovers_a_lagging_arm():
    rng, episodes = np.random.default_rng(0), []
    for _ in range(6):
        actions, poses, move = rng.uniform(-1, 1, (80, 6)), [(np.zeros(3), np.array([0, 0, 0, 1.0]))], np.zeros(3)
        for action in actions[:-1]:
            move = 0.5 * move + 0.005 * action[:3]
            poses.append((poses[-1][0] + move, poses[-1][1]))
        episodes.append((poses, actions, [False] * 80))
    path = forecast(np.ones((3, 7)), np.r_[0.01, np.zeros(5)], np.zeros(6), fit(episodes))
    assert np.allclose(path, forecast(np.full((3, 7), 9.0), np.r_[0.01, np.zeros(5)], np.zeros(6), fit(episodes)))  # commands saturate
    assert np.allclose(path[:, 0], np.cumsum([0.01, 0.01, 0.01]), atol=2e-4) and np.allclose(path[:, 1], np.cumsum([0.005, 0.0075, 0.00875]), atol=2e-4)

def camera(eye, target, size=96, focal=96.0):
    """Upright pinhole looking from eye to target, and the (H, W, 3) world rays with unit depth along the optical axis."""
    forward = (target - eye) / np.linalg.norm(target - eye)
    right = np.cross(forward, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    extrinsic = np.eye(4)
    extrinsic[:3] = np.c_[right, np.cross(forward, right), forward, eye]
    intrinsic = np.array([[focal, 0, size / 2], [0, focal, size / 2], [0, 0, 1]])
    return intrinsic, extrinsic

def render(intrinsic, extrinsic, boxes, size=96):
    """Depth of a table at z = 0 with boxes on it, by sphere tracing the exact distance."""
    v, u = np.indices((size, size))
    ray = (np.stack([u, v, np.ones_like(u)], -1) @ np.linalg.inv(intrinsic).T @ extrinsic[:3, :3].T).reshape(-1, 3)
    depth = np.zeros(len(ray))
    for _ in range(200):
        point = extrinsic[:3, 3] + ray * depth[:, None]
        depth += np.minimum(box_field(point, boxes)[0], np.abs(point[:, 2])) / np.linalg.norm(ray, axis=1)
    return depth.reshape(size, size)

def test_camera_scene_matches_the_exact_distance():
    boxes = np.array([np.r_[[0, 0, 0.1], np.eye(3).ravel(), [0.05, 0.05, 0.1]]])
    observation = {}
    for name, eye in (("agentview", [0.9, 0.1, 0.7]), ("backview", [-0.2, 0.9, 0.7])):
        intrinsic, extrinsic = camera(np.array(eye), np.array([0, 0, 0.1]))
        observation |= {f"{name}_depth": render(intrinsic, extrinsic, boxes)[::-1, :, None], f"{name}_intrinsic": intrinsic, f"{name}_extrinsic": extrinsic, f"{name}_target_mask": np.zeros((96, 96)), f"{name}_robot_mask": np.zeros((96, 96))}
    scene = Scene()
    scene.update(observation, np.array([[0.3, 0.3, 1.0, 0.05]]))
    probes = np.array([[0.09, 0, 0.12], [0, 0.08, 0.12], [0, 0, 0.24], [0.3, 0.2, 0.05], [0.04, 0.0, 0.12]])  # beside, above, over the table, inside
    exact = np.minimum(box_field(probes, boxes)[0], probes[:, 2])
    distance, gradient = scene(probes)
    assert np.allclose(distance, exact, atol=0.01)
    assert gradient[0, 0] > 0.9 and gradient[2, 2] > 0.9 and gradient[4, 0] > 0.8
