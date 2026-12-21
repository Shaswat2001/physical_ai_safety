import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.spatial.transform import Rotation

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "aegis"), str(Path(__file__).resolve().parents[1] / "omniguide")]
from assessment import ObstacleVLM, back_project, default_device, mvee, preprocess, support_height, workspace_objects
from perception import task_targets

class ObjectNamer(ObstacleVLM):
    @torch.inference_mode()
    def __call__(self, image, name, targets=(), prompt="The task objects are: {targets}. They are never obstacles. Look for the {name} in the image. Give a uniquely identifiable name for it including both color and object type. If it is not visible, or it is one of the task objects, answer none. Output only the name, with no additional words."):
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt.format(name=name, targets=", ".join(targets) or "none")}]}]
        text = self.processor.apply_chat_template(messages, add_generation_prompt=True)
        inputs = self.processor(text=[text], images=[Image.fromarray(image)], return_tensors="pt").to(self.device, dtype=self.model.dtype)
        output = self.model.generate(**inputs, max_new_tokens=20, do_sample=False)
        answer = self.processor.batch_decode(output[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        return answer.strip().strip(".").splitlines()[0].lower()

class Grounder:
    def __init__(self, model="google/owlv2-base-patch16-ensemble", device=None, threshold=0.1):
        from transformers import Owlv2ForObjectDetection, Owlv2Processor

        self.device, self.threshold = device or default_device(), threshold
        self.processor = Owlv2Processor.from_pretrained(model)
        self.model = Owlv2ForObjectDetection.from_pretrained(model).to(self.device).eval()

    @torch.inference_mode()
    def __call__(self, image, query):
        inputs = self.processor(text=[[f"a photo of a {query}"]], images=Image.fromarray(image), return_tensors="pt").to(self.device)
        result = self.processor.post_process_object_detection(self.model(**inputs), threshold=self.threshold, target_sizes=[(max(image.shape[:2]),) * 2])[0]
        if not len(result["scores"]):
            return None, 0.0
        best = result["scores"].argmax()
        return result["boxes"][best].tolist(), result["scores"][best].item()

def tensor(value):
    return torch.as_tensor(np.asarray(value), dtype=torch.float64)

def turn(axis, angle):
    cross = torch.zeros(3, 3, dtype=torch.float64)
    cross[0, 1], cross[0, 2], cross[1, 2] = -axis[2], axis[1], -axis[0]
    cross = cross - cross.T
    return torch.eye(3, dtype=torch.float64) + torch.sin(angle) * cross + (1 - torch.cos(angle)) * cross @ cross

class Robot:
    def __init__(self, model=Path(__file__).with_name("panda.json"), lower=(-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973), upper=(2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973)):
        spec = json.loads(Path(model).read_text())
        self.chain = [(name, parent, tensor(pos), tensor(Rotation.from_quat(quat, scalar_first=True).as_matrix()), axis and tensor(axis), kind) for name, parent, pos, quat, axis, kind in spec["chain"]]
        self.names = list(spec["links"])
        self.centers = tensor([spec["links"][name][0] for name in self.names])
        self.link_axes = tensor([spec["links"][name][1] for name in self.names])
        self.rotations = tensor([Rotation.from_quat(spec["links"][name][2]).as_matrix() for name in self.names])
        self.lower, self.upper = tensor(lower), tensor(upper)
        self.base = (torch.zeros(3, dtype=torch.float64), torch.eye(3, dtype=torch.float64))
        self.carried = None

    @property
    def axes(self):
        return self.link_axes if self.carried is None else torch.cat([self.link_axes, self.carried[3][None]])

    def attach(self, joints, gripper, ellipsoid, frame="gripper0_right_gripper"):
        position, orientation = self.poses(joints, gripper)[0][frame]
        center, rotation, axes = (tensor(value) for value in ellipsoid)
        self.carried = (frame, orientation.T @ (center - position), orientation.T @ rotation, axes)

    def poses(self, joints, gripper):
        joints, gripper = tensor(joints) if not torch.is_tensor(joints) else joints, tensor(gripper)
        pose, frames, arm, fingers = {"robot0_base": self.base}, [], 0, 0
        for name, parent, offset, rotation, axis, kind in self.chain:
            position, orientation = pose[parent]
            position, orientation = position + orientation @ offset, orientation @ rotation
            if kind == 3:
                orientation = orientation @ turn(axis, joints[arm])
                frames.append((position, orientation @ axis))
                arm += 1
            if kind == 2:
                position = position + orientation @ (axis * gripper[fingers])
                fingers += 1
            pose[name] = (position, orientation)
        return pose, frames

    def calibrate(self, observation):
        self.base = (torch.zeros(3, dtype=torch.float64), torch.eye(3, dtype=torch.float64))
        pose, _ = self.poses(observation["robot0_joint_pos"], observation["robot0_gripper_qpos"])
        rotation = tensor(Rotation.from_quat(observation["robot0_eef_quat"]).as_matrix()) @ pose["robot0_right_hand"][1].T
        self.base = (tensor(observation["robot0_eef_pos"]) - rotation @ pose["gripper0_eef"][0], rotation)

    def placed(self, joints, gripper):
        pose, _ = self.poses(joints, gripper)
        positions = torch.stack([pose[name][0] for name in self.names])
        orientations = torch.stack([pose[name][1] for name in self.names])
        centers, rotations = positions + (orientations @ self.centers[:, :, None])[..., 0], orientations @ self.rotations
        if self.carried is None:
            return centers, rotations
        frame, center, rotation, _ = self.carried
        position, orientation = pose[frame]
        return torch.cat([centers, (position + orientation @ center)[None]]), torch.cat([rotations, (orientation @ rotation)[None]])

    def ellipsoids(self, joints, gripper):
        centers, rotations = self.placed(joints, gripper)
        return {name: (center.numpy(), rotation.numpy(), axes.numpy()) for name, center, rotation, axes in zip(self.names + ["carried"], centers, rotations, self.axes)}

    def jacobian(self, joints, gripper):
        pose, frames = self.poses(joints, gripper)
        tip = pose["gripper0_eef"][0]
        return torch.stack([torch.cat([torch.linalg.cross(axis, tip - position), axis]) for position, axis in frames], dim=1)

    def predict(self, joints, gripper, chunk, gain=(0.013, 0.08), damping=0.05, max_step=0.1):
        joints, chunk = tensor(joints), chunk if torch.is_tensor(chunk) else tensor(chunk)
        twists = torch.cat([chunk[:, :3] * gain[0], chunk[:, 3:6] * gain[1]], dim=1)
        trajectory, centers, rotations = [], [], []
        for twist in twists:
            jacobian = self.jacobian(joints, gripper)
            step = jacobian.T @ torch.linalg.solve(jacobian @ jacobian.T + damping**2 * torch.eye(6, dtype=torch.float64), twist)
            joints = torch.clamp(joints + step.clamp(-max_step, max_step), self.lower, self.upper)
            center, rotation = self.placed(joints, gripper)
            trajectory.append(joints), centers.append(center), rotations.append(rotation)
        return torch.stack(trajectory), torch.stack(centers), torch.stack(rotations)

def sphere(count=128):
    index = torch.arange(count, dtype=torch.float64) + 0.5
    height, angle = 1 - 2 * index / count, torch.pi * (1 + 5**0.5) * index
    radius = torch.sqrt(1 - height**2)
    return torch.stack([radius * torch.cos(angle), radius * torch.sin(angle), height], dim=1)

def signed_distance(points, center, rotation, axes):
    local = ((points - center[..., None, :]) @ rotation)
    scaled = torch.linalg.norm(local / axes[..., None, :], dim=-1)
    return torch.linalg.norm(local, dim=-1) * (1 - 1 / scaled.clamp_min(1e-9))

def clearance(centers, rotations, axes, obstacles, samples=128):
    directions = sphere(samples)
    obstacle_centers = tensor([center for center, _, _ in obstacles])
    obstacle_rotations = tensor([rotation for _, rotation, _ in obstacles])
    obstacle_axes = tensor([size for _, _, size in obstacles])
    link_points = centers[..., None, :] + (directions * axes[:, None]) @ rotations.transpose(-1, -2)
    obstacle_points = obstacle_centers[:, None] + (directions * obstacle_axes[:, None]) @ obstacle_rotations.transpose(-1, -2)
    to_obstacles = signed_distance(link_points[:, :, None], obstacle_centers, obstacle_rotations, obstacle_axes).amin(dim=(1, 3))
    to_links = signed_distance(obstacle_points[None, None], centers[:, :, None], rotations[:, :, None], axes[None, :, None]).amin(dim=(1, 3))
    return torch.minimum(to_obstacles, to_links)

def inside(points, ellipsoid, scale=1.0):
    center, rotation, axes = ellipsoid
    return np.linalg.norm((points - center) @ rotation / (axes * scale), axis=-1) <= 1

def scene(observation, cameras=("agentview", "backview")):
    images = {camera: np.ascontiguousarray(observation[f"{camera}_image"][::-1]) for camera in cameras}
    depths = {camera: observation[f"{camera}_depth"][::-1, :, 0] for camera in cameras}
    return images, depths, support_height(depths["agentview"], observation["agentview_intrinsic"], observation["agentview_extrinsic"])

def detect(observation, label, grounder, robot=(), min_points=4, merge=0.05):
    images, depths, support = scene(observation)
    views = []
    for camera in images:
        box, score = grounder(images[camera], label)
        if not box:
            continue
        cloud = back_project(box, depths[camera], observation[f"{camera}_intrinsic"], observation[f"{camera}_extrinsic"])
        for link in robot:
            cloud = cloud[~inside(cloud, link)]
        cloud = preprocess(cloud, support, keep=1.0)
        if len(cloud) >= min_points:
            views.append((score, cloud))
    if not views:
        return None
    views.sort(key=lambda view: -view[0])
    score, cloud = views[0]
    if len(views) > 1 and np.linalg.norm(views[1][1].mean(0) - cloud.mean(0)) <= merge:
        cloud = np.concatenate([cloud, views[1][1]])
    return score, cloud

def obstacle_ellipsoids(observation, namer, grounder, bddl, robot=()):
    image = scene(observation)[0]["agentview"]
    targets, detections = task_targets(str(observation["instruction"]), bddl), []
    for name in workspace_objects(str(observation["instruction"]), bddl):
        label = namer(image, name, targets)
        found = None if label.startswith("none") else detect(observation, label, grounder, robot)
        if found:
            detections.append((found[0], label, found[1], mvee(found[1])))
    kept = {}
    for _, name, cloud, ellipsoid in sorted(detections, key=lambda detection: -detection[0]):
        match = next((other for other, (_, fit) in kept.items() if inside(ellipsoid[0], fit) or inside(fit[0], ellipsoid)), None)
        if match:
            cloud = np.concatenate([kept[match][0], cloud])
            kept[match] = (cloud, mvee(cloud))
        else:
            kept[name] = (cloud, ellipsoid)
    return {name: fit for name, (_, fit) in kept.items()}

def target_labels(observation, namer, bddl, prompt="Look for the {name} in the image. Give a uniquely identifiable name for it including both color and object type. Output only the name, with no additional words."):
    image = scene(observation)[0]["agentview"]
    labels = {name: namer(image, name, prompt=prompt) for name in task_targets(str(observation["instruction"]), bddl)}
    return {name: name if label.startswith("none") else label for name, label in labels.items()}

def target_ellipsoids(observation, labels, grounder, robot=()):
    found = {name: detect(observation, label, grounder, robot) for name, label in labels.items()}
    return {name: mvee(hit[1]) for name, hit in found.items() if hit}

def follows(before, after, shift, move=0.02, tolerance=0.02):
    motion = np.asarray(after) - np.asarray(before)
    return np.linalg.norm(motion) > move and np.linalg.norm(motion - shift) < tolerance
