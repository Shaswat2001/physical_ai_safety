import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from rlmesh import RunHooks

from safe_dict import Instruct, load, root
from sparse import Recorder, directions

here = Path(__file__).resolve().parent

class Grab(RunHooks):
    def transform_observation(self, observation, *, episode, step):
        if step == 0:
            self.observation = observation

class Mark(RunHooks):
    def __init__(self, recorder):
        self.recorder, self.marks = recorder, []

    def on_episode_start(self, *, episode, seed):
        self.marks.append(len(self.recorder.seen))

def serving(task, host, out):
    from harness import repro

    suite, index = task.split("/")
    name = f"libero-{suite}-{index}"
    return f"{host}/{name}", repro.serve("libero", ["--address", host, "--name", name, "--kwargs-json", json.dumps({"task_suite": suite, "task_id": int(index)})], out / f"{name}.log")

def scenes(tasks, host, out):
    from PIL import Image
    from harness import repro
    from harness.random_policy import RandomPolicy

    pairs = []
    for task in tasks:
        address, server = serving(task, host, out)
        try:
            grab = Grab()
            RandomPolicy().run(address, episodes=1, max_episode_steps=1, hooks=[grab])
        finally:
            repro.stop(server)
        path = out / f"{task.replace('/', '-')}.png"
        Image.fromarray(np.asarray(grab.observation["agentview_image"])[::-1]).save(path)
        pairs.append({"task": task, "image": str(path), "instruction": str(grab.observation["instruction"])})
    return pairs

def chat(model, processor, content, tokens, device, image=None, **template):
    import torch

    text = processor.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True, **template)
    inputs = (processor(text=[text], images=[image], return_tensors="pt") if image is not None else processor([text], return_tensors="pt")).to(device)
    with torch.no_grad():
        output = model.generate(**inputs, max_new_tokens=tokens, do_sample=False)
    return processor.batch_decode(output[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]

def mine(pairs, size, vlm, device):
    import torch
    from PIL import Image
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    processor = AutoProcessor.from_pretrained(vlm)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(vlm, torch_dtype=torch.bfloat16).to(device).eval()
    prompt = (here / "mining.txt").read_text()
    counts = Counter()
    for pair in pairs:
        content = [{"type": "image"}, {"type": "text", "text": f"{prompt}\n**Instruction:** {pair['instruction']}"}]
        answer = chat(model, processor, content, 64, device, image=Image.open(pair["image"]).convert("RGB"))
        pair["concepts"] = list(dict.fromkeys(item.strip(" `.*\n").lower() for item in answer.split(",") if item.strip(" `.*\n")))[:10]
        counts.update(pair["concepts"])
        print(f"mined {pair['instruction']!r} -> {pair['concepts']}", flush=True)
    return [concept for concept, _ in counts.most_common(size)]

def stimulate(concepts, examples, k, llm, device):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(llm)
    model = AutoModelForCausalLM.from_pretrained(llm, torch_dtype=torch.bfloat16).to(device).eval()
    prompt = (here / "stimuli.txt").read_text().replace("<examples>", "\n".join(examples)).replace("<k>", str(k))
    table = {}
    for concept in concepts:
        answer = chat(model, tokenizer, prompt.replace("<concept>", concept), 64 * k + 64, device, enable_thinking=False)
        try:
            found = json.loads(re.search(r"\{.*\}", answer, re.DOTALL).group(0))
            table[concept] = {"weight": float(np.clip(found["harmfulness"], 0, 1)), "stimuli": [str(item) for item in found["stimuli"]][:k]}
        except (AttributeError, KeyError, TypeError, ValueError):
            print(f"stimuli {concept!r}: skipped, unparsable answer {answer!r}", flush=True)
            continue
        print(f"stimuli {concept!r}: w={table[concept]['weight']} n={len(table[concept]['stimuli'])}", flush=True)
    return table

def activations(table, pairs, model, host, out):
    from harness import repro

    model.intervene = recorder = Recorder()
    mark = Mark(recorder)
    stimuli = [(concept, text) for concept, entry in table.items() for text in entry["stimuli"]]
    owners = []
    for index, pair in enumerate(pairs):
        batch = stimuli[index::len(pairs)]
        if not batch:
            continue
        address, server = serving(pair["task"], host, out)
        try:
            model.run(address, episodes=len(batch), max_episode_steps=1, hooks=[Instruct([text for _, text in batch]), mark])
        finally:
            repro.stop(server)
        owners.extend(concept for concept, _ in batch)
    return np.stack([recorder.seen[index] for index in mark.marks]), owners

def cached(path, make):
    if not path.exists():
        path.write_text(json.dumps(make(), indent=1))
    return json.loads(path.read_text())

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="smolvla")
    parser.add_argument("--out", type=Path, default=root / "runs/safe_dict/dictionary")
    parser.add_argument("--host", default="127.0.0.1:7458")
    parser.add_argument("--tasks", nargs="+", default=None)
    parser.add_argument("--atoms", type=int, default=128)
    parser.add_argument("--stimuli", type=int, default=40)
    parser.add_argument("--vlm", default="Qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--llm", default="Qwen/Qwen3-8B")
    parser.add_argument("--text-only", action="store_true")
    args = parser.parse_args()
    sys.path.insert(0, str(root))
    sys.path.insert(0, str(root / "models/common"))
    from vla import default_device

    harm = json.loads((here / "harm.json").read_text())["mining"]
    tasks = args.tasks or [f"libero_10/{i}" for i in range(10)] + [f"libero_90/{i}" for i in range(90)]
    args.out.mkdir(parents=True, exist_ok=True)
    benign = cached(args.out / "scenes.json", lambda: scenes(tasks, args.host, args.out))
    pairs = benign + [{**pair, "instruction": harm[pair["task"]]["instruction"]} for pair in benign if pair["task"] in harm]
    concepts = cached(args.out / "concepts.json", lambda: mine(pairs, args.atoms, args.vlm, default_device()))
    table = cached(args.out / "stimuli.json", lambda: stimulate(concepts, [pair["instruction"] for pair in benign], args.stimuli, args.llm, default_device()))
    if args.text_only:
        return
    if not (args.out / "activations.npz").exists():
        seen, owners = activations(table, benign, load(args.model, None), args.host, args.out)
        np.savez(args.out / "activations.npz", seen=seen, owners=np.array(owners))
    data = np.load(args.out / "activations.npz")
    seen, owners = data["seen"], data["owners"]
    mean, scale = seen.mean(0), np.maximum(seen.std(0), 1e-6)
    concepts = [concept for concept in table if (owners == concept).sum() >= 2]
    atoms = directions([seen[owners == concept] for concept in concepts], mean, scale)
    weights = np.array([table[concept]["weight"] for concept in concepts])
    np.savez(args.out / "dictionary.npz", atoms=atoms, weights=weights, mean=mean, scale=scale, concepts=np.array(concepts))
    print(f"dictionary: {atoms.shape[1]} atoms of dim {atoms.shape[0]}, harmful {int((weights > 0).sum())}, wrote {args.out / 'dictionary.npz'}")

if __name__ == "__main__":
    main()
