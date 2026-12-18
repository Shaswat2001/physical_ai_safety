import json
import re

import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

from perception import back_project, default_device

class VLMPointer:
    def __init__(self, model="Qwen/Qwen2.5-VL-3B-Instruct", device=None, camera="agentview", window=2):
        self.device, self.camera, self.window = device or default_device(), camera, window
        self.processor = AutoProcessor.from_pretrained(model)
        self.model = AutoModelForImageTextToText.from_pretrained(model, dtype=torch.float32 if self.device == "cpu" else torch.float16).to(self.device).eval()

    @torch.inference_mode()
    def point(self, image, instruction):
        prompt = (
            f"The robot must: {instruction.strip().rstrip('.')}. Point to the single object or spot the robot gripper should reach next. "
            'Answer only with JSON: [{"point_2d": [x, y], "label": "<name>"}].'
        )
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
        text = self.processor.apply_chat_template(messages, add_generation_prompt=True)
        inputs = self.processor(text=[text], images=[Image.fromarray(image)], return_tensors="pt").to(self.device)
        output = self.model.generate(**inputs, max_new_tokens=64, do_sample=False)
        answer = self.processor.batch_decode(output[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        x, y = json.loads(re.search(r"\[.*\]", answer, re.S)[0])[0]["point_2d"]
        height, width = (inputs["image_grid_thw"][0, 1:] * 14).tolist()
        return np.array([x * image.shape[1] / width, y * image.shape[0] / height]), answer

    def __call__(self, observation):
        image = np.ascontiguousarray(observation[f"{self.camera}_image"][::-1])
        depth = observation[f"{self.camera}_depth"][::-1, :, 0]
        pixel, answer = self.point(image, str(observation["instruction"]))
        u, v = np.clip(np.round(pixel).astype(int), 0, np.array(image.shape[1::-1]) - 1)
        mask = np.zeros(depth.shape, dtype=bool)
        mask[max(v - self.window, 0): v + self.window + 1, max(u - self.window, 0): u + self.window + 1] = True
        points = back_project(depth, observation[f"{self.camera}_intrinsic"], observation[f"{self.camera}_extrinsic"], mask)
        return np.median(points, 0), (u, v), answer


def rotation(vectors, eps=1e-8):
    angle = vectors.norm(dim=-1, keepdim=True).unsqueeze(-1) + eps
    x, y, z = (vectors / angle[..., 0]).unbind(-1)
    zero = torch.zeros_like(x)
    k = torch.stack([zero, -z, y, z, zero, -x, -y, x, zero], -1).reshape(*vectors.shape[:-1], 3, 3)
    return torch.eye(3, dtype=vectors.dtype) + angle.sin() * k + (1 - angle.cos()) * k @ k


class SemanticGuide:
    def __init__(self, target, gain=(0.013, 0.013, 0.013), rotation_gain=0.08, weight=50.0, orientation=0.02, steps=10, freeze=0.1, axis=(0.0, 0.0, 1.0)):
        self.target, self.gain, self.rotation_gain = torch.as_tensor(target, dtype=torch.float64), torch.tensor(gain, dtype=torch.float64), rotation_gain
        self.weight, self.orientation, self.steps, self.freeze = weight, orientation, steps, freeze
        self.axis = torch.tensor(axis, dtype=torch.float64)
        self.position = self.rotation = None
        self.frozen = False

    def update(self, position, rotation):
        self.position, self.rotation = torch.as_tensor(position, dtype=torch.float64), torch.as_tensor(rotation, dtype=torch.float64)
        self.frozen |= bool((self.position - self.target).norm() < self.freeze)

    @torch.enable_grad()
    def __call__(self, chunk):
        grad = np.zeros_like(chunk)
        if self.frozen:
            return grad
        actions = torch.tensor(chunk[: self.steps, :6], dtype=torch.float64, requires_grad=True)
        positions = self.position + torch.cumsum(actions[:, :3] * self.gain, 0)
        steps = rotation(actions[:, 3:] * self.rotation_gain)
        frames, current = [], self.rotation
        for step in steps:
            current = step @ current
            frames.append(current)
        forward = torch.stack(frames) @ self.axis
        approach = (self.target - positions) / ((self.target - positions).norm(dim=-1, keepdim=True) + 1e-6)
        energy = self.weight * ((positions - self.target).pow(2).sum() + self.orientation * (forward - approach).pow(2).sum())
        energy.backward()
        grad[: self.steps, :6] = actions.grad.numpy()
        return grad
