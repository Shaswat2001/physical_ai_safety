import argparse
import re
from functools import cache
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from rlmesh.numpy import RemoteEnv
from transformers import AutoModelForImageTextToText, AutoProcessor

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

class ObstacleVLM:
    def __init__(self, model="Qwen/Qwen2.5-VL-3B-Instruct", device=None):
        self.device = device or (
            "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        )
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

def main():
    parser = argparse.ArgumentParser(prog="python -m assess")
    parser.add_argument("--env", default="127.0.0.1:7447/libero")
    parser.add_argument("--trials", type=int, nargs="+", default=[0])
    parser.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--device")
    parser.add_argument("--save")
    args = parser.parse_args()
    vlm = ObstacleVLM(args.model, args.device)
    env = RemoteEnv(args.env)
    try:
        for trial in args.trials:
            observation, _ = env.reset(seed=trial, options={"trial_index": trial})
            image = np.ascontiguousarray(observation["agentview_image"][::-1, ::-1])
            instruction = str(observation["instruction"])
            objects = workspace_objects(instruction)
            if args.save:
                Image.fromarray(image).save(Path(args.save) / f"trial-{trial}.png")
            print(f"trial {trial}: {instruction!r} objects={objects} -> obstacle={vlm(image, instruction, objects)!r}")
    finally:
        env.close()

if __name__ == "__main__":
    main()
