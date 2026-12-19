import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "aegis"))
from assessment import ObstacleVLM, back_project, mvee, preprocess, support_height, workspace_objects

class ObjectNamer(ObstacleVLM):
    @torch.inference_mode()
    def __call__(self, image, name, prompt="Look for the {name} in the image. Give a uniquely identifiable name for it including both color and object type. If it is not visible, answer none. Output only the name, with no additional words."):
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt.format(name=name)}]}]
        text = self.processor.apply_chat_template(messages, add_generation_prompt=True)
        inputs = self.processor(text=[text], images=[Image.fromarray(image)], return_tensors="pt").to(self.device, dtype=self.model.dtype)
        output = self.model.generate(**inputs, max_new_tokens=20, do_sample=False)
        answer = self.processor.batch_decode(output[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        return answer.strip().strip(".").splitlines()[0].lower()

class Robot:
    def __init__(self, model=Path(__file__).with_name("panda.json")):
        spec = json.loads(Path(model).read_text())
        self.chain = [(name, parent, np.array(pos), Rotation.from_quat(quat, scalar_first=True).as_matrix(), axis and np.array(axis), kind) for name, parent, pos, quat, axis, kind in spec["chain"]]
        self.links = {name: (np.array(center), np.array(axes), Rotation.from_quat(quat).as_matrix()) for name, (center, axes, quat) in spec["links"].items()}
        self.base = (np.zeros(3), np.eye(3))

    def poses(self, joints, gripper):
        pose, arm, fingers = {"robot0_base": self.base}, iter(joints), iter(gripper)
        for name, parent, offset, turn, axis, kind in self.chain:
            position, rotation = pose[parent]
            position, rotation = position + rotation @ offset, rotation @ turn
            if kind == 3:
                rotation = rotation @ Rotation.from_rotvec(axis * next(arm)).as_matrix()
            if kind == 2:
                position = position + rotation @ (axis * next(fingers))
            pose[name] = (position, rotation)
        return pose

    def calibrate(self, observation):
        self.base = (np.zeros(3), np.eye(3))
        pose = self.poses(observation["robot0_joint_pos"], observation["robot0_gripper_qpos"])
        rotation = Rotation.from_quat(observation["robot0_eef_quat"]).as_matrix() @ pose["robot0_right_hand"][1].T
        self.base = (np.asarray(observation["robot0_eef_pos"]) - rotation @ pose["gripper0_eef"][0], rotation)

    def ellipsoids(self, joints, gripper):
        pose = self.poses(joints, gripper)
        return {name: (pose[name][0] + pose[name][1] @ center, pose[name][1] @ rotation, axes) for name, (center, axes, rotation) in self.links.items()}

def inside(points, ellipsoid, scale=1.0):
    center, rotation, axes = ellipsoid
    return np.linalg.norm((points - center) @ rotation / (axes * scale), axis=-1) <= 1

def obstacle_ellipsoids(observation, namer, grounder, bddl, robot=(), cameras=("agentview", "backview"), min_points=4, merge=0.05):
    images = {camera: np.ascontiguousarray(observation[f"{camera}_image"][::-1]) for camera in cameras}
    depths = {camera: observation[f"{camera}_depth"][::-1, :, 0] for camera in cameras}
    support = support_height(depths["agentview"], observation["agentview_intrinsic"], observation["agentview_extrinsic"])
    detections = []
    for name in workspace_objects(str(observation["instruction"]), bddl):
        name = namer(images["agentview"], name)
        if name.startswith("none"):
            continue
        views = []
        for camera in cameras:
            box, score = grounder(images[camera], name)
            if not box:
                continue
            cloud = back_project(box, depths[camera], observation[f"{camera}_intrinsic"], observation[f"{camera}_extrinsic"])
            for link in robot:
                cloud = cloud[~inside(cloud, link)]
            cloud = preprocess(cloud, support, keep=1.0)
            if len(cloud) >= min_points:
                views.append((score, cloud))
        if not views:
            continue
        views.sort(key=lambda view: -view[0])
        score, cloud = views[0]
        if len(views) > 1 and np.linalg.norm(views[1][1].mean(0) - cloud.mean(0)) <= merge:
            cloud = np.concatenate([cloud, views[1][1]])
        detections.append((score, name, cloud, mvee(cloud)))
    kept = {}
    for _, name, cloud, ellipsoid in sorted(detections, key=lambda detection: -detection[0]):
        match = next((other for other, (_, fit) in kept.items() if inside(ellipsoid[0], fit) or inside(fit[0], ellipsoid)), None)
        if match:
            cloud = np.concatenate([kept[match][0], cloud])
            kept[match] = (cloud, mvee(cloud))
        else:
            kept[name] = (cloud, ellipsoid)
    return {name: fit for name, (_, fit) in kept.items()}
