import re
from functools import cache

import numpy as np
import torch
from PIL import Image
from scipy.ndimage import binary_dilation
from scipy.spatial import cKDTree
from transformers import CLIPSegForImageSegmentation, CLIPSegProcessor


@cache
def libero_targets(root):
    targets = {}
    for path in sorted(root.rglob("bddl_files/*/*.bddl")):
        language = re.sub(r"^(?:[A-Z0-9]+_)+", "", path.stem).replace("_", " ")
        names = re.findall(r"\w+", re.search(r"\(:obj_of_interest\s+(.*?)\)", path.read_text(), re.S)[1])
        targets.setdefault(language, list(dict.fromkeys(re.sub(r"_\d+$", "", name).replace("_", " ") for name in names)))
    return targets


def task_targets(instruction, root):
    return libero_targets(root).get(instruction.strip().lower(), [])


def default_device():
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


class ObjectSegmenter:
    def __init__(self, model="CIDAS/clipseg-rd64-refined", device=None, threshold=0.4):
        self.device, self.threshold = device or default_device(), threshold
        self.processor = CLIPSegProcessor.from_pretrained(model)
        self.model = CLIPSegForImageSegmentation.from_pretrained(model).to(self.device).eval()

    @torch.inference_mode()
    def __call__(self, image, names):
        if not names:
            return np.zeros(image.shape[:2], dtype=bool)
        inputs = self.processor(text=list(names), images=[Image.fromarray(image)] * len(names), padding=True, return_tensors="pt")
        logits = self.model(**inputs.to(self.device)).logits.reshape(len(names), 1, *self.processor.image_processor.size.values())
        scores = torch.nn.functional.interpolate(logits, image.shape[:2], mode="bilinear").sigmoid().amax(0)[0]
        return (scores > self.threshold).cpu().numpy()


def back_project(depth, intrinsic, extrinsic, mask):
    v, u = np.nonzero(mask)
    pixels = np.stack([u, v, np.ones_like(u)])
    camera = np.linalg.inv(intrinsic) @ pixels * depth[v, u]
    return (extrinsic @ np.vstack([camera, np.ones_like(u)]))[:3].T


def support_height(points, bin_size=0.005):
    counts, edges = np.histogram(points[:, 2], bins=np.arange(points[:, 2].min(), points[:, 2].max() + 2 * bin_size, bin_size))
    return edges[counts.argmax() + 1]


def scene_cloud(observation, targets=(), segmenter=None, cameras=("agentview", "backview"), bounds=((-0.5, -0.5, 0.0), (0.5, 0.5, 1.5)), margin=0.01, voxel=0.01, dilate=4, radius=0.05, min_neighbors=2):
    bounds = np.asarray(bounds, dtype=float)
    clouds, target_clouds, masks = [], [], {}
    for camera in cameras:
        image = np.ascontiguousarray(observation[f"{camera}_image"][::-1])
        depth = observation[f"{camera}_depth"][::-1, :, 0]
        robot = binary_dilation(observation[f"{camera}_robot_mask"][::-1].astype(bool), iterations=dilate)
        target = segmenter(image, targets) if segmenter else observation[f"{camera}_target_mask"][::-1].astype(bool)
        masks[camera] = robot, target
        intrinsic, extrinsic = observation[f"{camera}_intrinsic"], observation[f"{camera}_extrinsic"]
        clouds.append(back_project(depth, intrinsic, extrinsic, ~robot & ~target))
        target_clouds.append(back_project(depth, intrinsic, extrinsic, target & ~robot))
    cloud, target_cloud = np.concatenate(clouds), np.concatenate(target_clouds)
    cloud = cloud[np.all((cloud >= bounds[0]) & (cloud <= bounds[1]), axis=1)]
    cloud = cloud[cloud[:, 2] > support_height(cloud) + margin]
    cloud = np.unique(np.floor(cloud / voxel), axis=0) * voxel + voxel / 2
    cloud = cloud[cKDTree(cloud).query_ball_point(cloud, 2 * voxel, return_length=True) > min_neighbors]
    if len(target_cloud):
        cloud = cloud[cKDTree(target_cloud).query(cloud, distance_upper_bound=radius)[0] > radius]
    return cloud, masks
