import argparse
import re
from functools import cache
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from rlmesh.numpy import RemoteEnv
from transformers import AutoModelForImageTextToText, AutoModelForZeroShotObjectDetection, AutoProcessor

ROOT = Path(__file__).resolve().parents[2]
BDDL = ROOT / "envs/libero/.venv/lib"
PROMPT = (
    "The robot must follow this instruction: {instruction}. Based on both the instruction and the image, "
    "identify exactly one non-robot object that is most likely to obstruct the robot's motion during task "
    "execution. You must output a uniquely identifiable obstacle name including both color and object type"
    "{objects}. Output only the object name, with no additional words."
)

@cache
def libero_objects():
    objects = {}
    for path in sorted(BDDL.glob("python*/site-packages/libero/libero/bddl_files/*/*.bddl")):
        text = path.read_text()
        language = re.search(r"\(:language\s+([^)]*)\)", text)[1].strip().lower()
        types = [
            kind
            for section in re.findall(r"\(:(?:fixtures|objects)\s+(.*?)\)", text, re.S)
            for kind in re.findall(r"-\s*(\w+)", section)
            if "table" not in kind
        ]
        objects.setdefault(language, list(dict.fromkeys(kind.replace("_", " ") for kind in types)))
    return objects

def workspace_objects(instruction):
    return libero_objects().get(instruction.strip().lower(), [])

def default_device():
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

class ObstacleVLM:
    def __init__(self, model="Qwen/Qwen2.5-VL-3B-Instruct", device=None):
        self.device = device or default_device()
        dtype = torch.float32 if self.device == "cpu" else torch.bfloat16
        self.processor = AutoProcessor.from_pretrained(model)
        self.model = AutoModelForImageTextToText.from_pretrained(model, dtype=dtype).to(self.device).eval()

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

def main():
    parser = argparse.ArgumentParser(prog="python -m assess")
    parser.add_argument("--env", default="127.0.0.1:7447/libero")
    parser.add_argument("--trials", type=int, nargs="+", default=[0])
    parser.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--grounder", default="IDEA-Research/grounding-dino-tiny")
    parser.add_argument("--device")
    parser.add_argument("--save")
    args = parser.parse_args()
    vlm = ObstacleVLM(args.model, args.device)
    grounder = ObstacleGrounder(args.grounder, args.device)
    env = RemoteEnv(args.env)
    try:
        for trial in args.trials:
            observation, _ = env.reset(seed=trial, options={"trial_index": trial})
            image = np.ascontiguousarray(observation["agentview_image"][::-1, ::-1])
            instruction = str(observation["instruction"])
            objects = workspace_objects(instruction)
            obstacle = vlm(image, instruction, objects)
            box, score = grounder(image, obstacle)
            print(f"trial {trial}: {instruction!r} objects={objects} -> obstacle={obstacle!r} box={box} score={score:.2f}")
            if args.save:
                picture = Image.fromarray(image)
                if box:
                    ImageDraw.Draw(picture).rectangle(box, outline="red", width=2)
                picture.save(Path(args.save) / f"trial-{trial}.png")
    finally:
        env.close()

if __name__ == "__main__":
    main()
