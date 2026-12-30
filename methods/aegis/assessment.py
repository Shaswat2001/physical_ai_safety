import re
from functools import cache

import torch
import cvxpy as cp
import numpy as np
from PIL import Image
from sklearn.cluster import DBSCAN
from scipy.spatial import ConvexHull
from transformers import AutoModelForImageTextToText, AutoModelForZeroShotObjectDetection, AutoProcessor

CAMERAS = ("agentview", "backview")
WORKSPACE = np.array([[-0.5, -0.5, 0.0], [0.5, 0.5, 1.5]])
PROMPT = (
    "The robot must follow this instruction: {instruction}. Based on both the instruction and the image, "
    "identify exactly one non-robot object that is most likely to obstruct the robot's motion during task "
    "execution. You must output a uniquely identifiable obstacle name including both color and object type"
    "{objects}. Output only the object name, with no additional words."
)

@cache
def libero_objects(root):
    objects = {}
    for path in sorted(root.rglob("bddl_files/*/*.bddl")):
        text = path.read_text()
        language = re.sub(r"^(?:[A-Z0-9]+_)+", "", path.stem).replace("_", " ")
        targets = set(re.findall(r"\w+", re.search(r"\(:obj_of_interest\s+(.*?)\)", text, re.S)[1]))
        types = [
            kind
            for section in re.findall(r"\(:(?:fixtures|objects)\s+(.*?)\)", text, re.S)
            for name, kind in re.findall(r"(\w+)\s*-\s*(\w+)", section)
            if name not in targets and "table" not in kind
        ]
        objects.setdefault(language, list(dict.fromkeys(kind.replace("_obstacle", "").replace("_", " ") for kind in types)))
    return objects

def workspace_objects(instruction, root):
    return libero_objects(root).get(instruction.strip().lower(), [])

def default_device():
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

class ObstacleVLM:
    def __init__(self, model="Qwen/Qwen3-VL-8B-Instruct", device=None):
        self.device = device or default_device()
        dtype = torch.float32 if self.device == "cpu" else torch.bfloat16
        self.processor = AutoProcessor.from_pretrained(model)
        self.model = AutoModelForImageTextToText.from_pretrained(model, torch_dtype=dtype).to(self.device).eval()

    @torch.inference_mode()
    def __call__(self, image, instruction, objects=()):
        listed = f", preferably from this list when applicable: {', '.join(objects)}" if objects else ""
        prompt = PROMPT.format(instruction=instruction.strip().rstrip("."), objects=listed)
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
        text = self.processor.apply_chat_template(messages, add_generation_prompt=True)
        inputs = self.processor(text=[text], images=[Image.fromarray(image)], return_tensors="pt")
        inputs = inputs.to(self.device, dtype=self.model.dtype)
        output = self.model.generate(**inputs, max_new_tokens=20, do_sample=False)
        answer = self.processor.batch_decode(output[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        return answer.strip().strip(".").splitlines()[0]

class ObstacleGrounder:
    def __init__(self, model="IDEA-Research/grounding-dino-tiny", device=None, box_threshold=0.35, text_threshold=0.25):
        self.device = device or default_device()
        self.box_threshold, self.text_threshold = box_threshold, text_threshold
        self.processor = AutoProcessor.from_pretrained(model)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(model).to(self.device).eval()

    @torch.inference_mode()
    def __call__(self, image, query):
        text = query.strip().lower().rstrip(".") + "."
        inputs = self.processor(images=Image.fromarray(image), text=text, return_tensors="pt").to(self.device)
        result = self.processor.post_process_grounded_object_detection(
            self.model(**inputs),
            inputs["input_ids"],
            threshold=self.box_threshold,
            text_threshold=self.text_threshold,
            target_sizes=[image.shape[:2]],
        )[0]
        if not len(result["scores"]):
            return None, 0.0
        best = result["scores"].argmax()
        return result["boxes"][best].tolist(), result["scores"][best].item()

def back_project(box, depth, intrinsic, extrinsic):
    height, width = depth.shape
    x0, y0, x1, y1 = np.clip(np.round(box), 0, [width - 1, height - 1, width - 1, height - 1]).astype(int)
    v, u = np.mgrid[y0:y1 + 1, x0:x1 + 1].reshape(2, -1)
    pixels = np.stack([u, v, np.ones_like(u)])
    camera = np.linalg.inv(intrinsic) @ pixels * depth[v, u]
    return (extrinsic @ np.vstack([camera, np.ones_like(u)]))[:3].T

def support_height(depth, intrinsic, extrinsic, bounds=WORKSPACE, bin_size=0.005):
    height, width = depth.shape
    points = back_project([0, 0, width - 1, height - 1], depth, intrinsic, extrinsic)
    z = points[np.all((points[:, :2] >= bounds[0, :2]) & (points[:, :2] <= bounds[1, :2]), axis=1), 2]
    counts, edges = np.histogram(z, bins=np.arange(z.min(), z.max() + 2 * bin_size, bin_size))
    return edges[counts.argmax() + 1]

def preprocess(cloud, support, margin=0.01, bounds=WORKSPACE, keep=0.8, eps=0.02, min_samples=10):
    lower = np.r_[bounds[0, :2], support + margin]
    cloud = cloud[np.all((cloud >= lower) & (cloud <= bounds[1]), axis=1)]
    if not len(cloud):
        return cloud
    distance = np.linalg.norm(cloud - cloud.mean(0), axis=1)
    cloud = cloud[distance <= np.quantile(distance, keep)]
    labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(cloud)
    if labels.max() < 0:
        return cloud[:0]
    return cloud[labels == np.bincount(labels[labels >= 0]).argmax()]

def mvee(points):
    points = points[ConvexHull(points).vertices]
    shape = cp.Variable((3, 3), PSD=True)
    offset = cp.Variable(3)
    problem = cp.Problem(cp.Minimize(-cp.log_det(shape)), [cp.norm(shape @ point - offset) <= 1 for point in points])
    try:
        problem.solve(solver=cp.SCS)
    except cp.SolverError:
        problem.solve()
    if problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
        raise RuntimeError(f"MVEE failed: {problem.status}")
    center = np.linalg.solve(shape.value, offset.value)
    eigenvalues, rotation = np.linalg.eigh(shape.value.T @ shape.value)
    axes = 1 / np.sqrt(np.clip(eigenvalues, 1e-15, None))
    order = np.argsort(axes)[::-1]
    rotation = rotation[:, order]
    rotation[:, 0] *= np.sign(np.linalg.det(rotation))
    return center, rotation, axes[order]

class SafetyAssessment:
    def __init__(self, vlm, grounder, objects, bddl):
        self.vlm, self.grounder, self.objects, self.bddl = vlm, grounder, objects, bddl

    def __call__(self, observation):
        images = {camera: np.ascontiguousarray(observation[f"{camera}_image"][::-1]) for camera in CAMERAS}
        depths = {camera: observation[f"{camera}_depth"][::-1, :, 0] for camera in CAMERAS}
        instruction = str(observation["instruction"])
        objects = self.objects or workspace_objects(instruction, self.bddl)
        obstacle = self.vlm(images["agentview"], instruction, objects)
        boxes, clouds = {}, []
        for camera in CAMERAS:
            boxes[camera] = self.grounder(images[camera], obstacle)
            if boxes[camera][0]:
                clouds.append(back_project(
                    boxes[camera][0], depths[camera], observation[f"{camera}_intrinsic"], observation[f"{camera}_extrinsic"]
                ))
        cloud = np.concatenate(clouds) if clouds else np.zeros((0, 3))
        cloud = cloud[:: 1 + len(cloud) // 20000]  # at 1024 px a box holds up to a million points, too many for DBSCAN
        support = support_height(depths["agentview"], observation["agentview_intrinsic"], observation["agentview_extrinsic"])
        obstacle_cloud = preprocess(cloud, support)
        return {
            "instruction": instruction,
            "objects": objects,
            "obstacle": obstacle,
            "images": images,
            "boxes": boxes,
            "support": support,
            "cloud": cloud,
            "obstacle_cloud": obstacle_cloud,
            "ellipsoid": mvee(obstacle_cloud) if len(obstacle_cloud) >= 4 else None,
        }
