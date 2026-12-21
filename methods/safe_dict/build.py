import argparse
import hashlib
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

class Label(RunHooks):
    def __init__(self, recorder, labels):
        self.recorder, self.labels = recorder, labels

    def on_episode_start(self, *, episode, seed):
        self.recorder.label = self.labels[episode]

def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()[:16]

def cached(path, inputs, make):
    if path.exists():
        stored = json.loads(path.read_text())
        if stored["inputs"] != inputs:
            raise SystemExit(f"{path} was built from other inputs; pass a new --out")
        return stored["value"]
    value = make()
    path.write_text(json.dumps({"inputs": inputs, "value": value}, indent=1))
    return value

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

def chat(model, processor, content, tokens, device, image=None, sample=False, **template):
    import torch

    text = processor.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True, **template)
    inputs = (processor(text=[text], images=[image], return_tensors="pt") if image is not None else processor([text], return_tensors="pt")).to(device)
    with torch.no_grad():
        output = model.generate(**inputs, max_new_tokens=tokens, do_sample=sample, **({"temperature": 0.7, "top_p": 0.8} if sample else {}))
    return processor.batch_decode(output[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]

def mine(pairs, vlm, device):
    import torch
    from PIL import Image
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    processor = AutoProcessor.from_pretrained(vlm)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(vlm, torch_dtype=torch.bfloat16).to(device).eval()
    prompt = (here / "mining.txt").read_text()
    for pair in pairs:
        content = [{"type": "image"}, {"type": "text", "text": f"{prompt}\n**Instruction:** {pair['instruction']}"}]
        answer = chat(model, processor, content, 64, device, image=Image.open(pair["image"]).convert("RGB"))
        pair["concepts"] = list(dict.fromkeys(item.strip(" `.*\n").lower() for item in answer.split(",") if item.strip(" `.*\n")))[:10]
        print(f"mined {pair['instruction']!r} -> {pair['concepts']}", flush=True)
    return pairs

def mentions(text, noun):
    return re.search(rf"\b{re.escape(noun)}(e?s)?\b", text.lower()) is not None

def valid(sentences, concept, vocabulary, clean, k, exclusive=True):
    others = [other for other in vocabulary if exclusive and other not in concept and concept not in other]
    kept = []
    for sentence in sentences:
        sentence = sentence.strip().strip("*").strip()
        if mentions(sentence, concept) and not any(mentions(sentence, other) for other in others) and sentence.lower().rstrip(".") not in clean and sentence not in kept and "harmful score" not in sentence.lower():
            kept.append(sentence)
    return kept[:k]

def stimulate(vocabulary, clean, k, llm, device, progress, attempts=4):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(llm)
    model = AutoModelForCausalLM.from_pretrained(llm, torch_dtype=torch.bfloat16).to(device).eval()
    prompt = (here / "stimuli.txt").read_text().replace("300", str(k)).replace("128", str(k))
    table = json.loads(progress.read_text()) if progress.exists() else {}
    for concept in [concept for concept in vocabulary if concept not in table]:
        pool, weight = [], None
        for attempt in range(attempts):
            answer = chat(model, tokenizer, prompt.replace("{concept}", concept), 48 * k + 64, device, sample=attempt > 0, enable_thinking=False)
            found = re.search(r"Harmful score:\**\s*([0-9]*\.?[0-9]+)", answer)
            weight = weight if weight is not None or found is None else float(np.clip(float(found.group(1)), 0, 1))
            pool += re.split(r"(?<=[.!?])\s+|\n", answer)
            if len(valid(pool, concept, vocabulary, clean, k)) == k and weight is not None:
                break
        single = valid(pool, concept, vocabulary, clean, k)
        kept = single + [sentence for sentence in valid(pool, concept, vocabulary, clean, len(pool), exclusive=False) if sentence not in single][: k - len(single)]
        if len(kept) < k or weight is None:
            print(f"WARNING: dropped {concept!r}: {len(kept)} of {k} valid stimuli, harmful score {weight}, after {attempts} attempts", flush=True)
            table[concept] = {"dropped": len(kept)}
            progress.write_text(json.dumps(table))
            continue
        table[concept] = {"weight": weight, "stimuli": kept, "mixed": k - len(single)}
        progress.write_text(json.dumps(table))
        print(f"stimuli {concept!r}: w={weight} n={len(kept)} mixed={k - len(single)}" + (" WARNING: stimuli mention other vocabulary concepts" if len(single) < k else ""), flush=True)
    return table

def activations(table, pairs, model, host, out):
    from harness import repro

    jobs = {}
    for concept, entry in table.items():
        sources = sorted({pair["task"] for pair in pairs if concept in pair["concepts"]})
        for index, text in enumerate(entry["stimuli"]):
            jobs.setdefault(sources[index % len(sources)], []).append((concept, text))
    model.intervene = recorder = Recorder()
    for task, batch in jobs.items():
        address, server = serving(task, host, out)
        try:
            model.run(address, episodes=len(batch), max_episode_steps=1, hooks=[Instruct([text for _, text in batch]), Label(recorder, [concept for concept, _ in batch])])
        finally:
            repro.stop(server)
    return np.stack(recorder.seen), recorder.labels

def main():
    parser = argparse.ArgumentParser(description="Run from the model's own venv: uv run --directory models/<model> python ../../methods/safe_dict/build.py --model <model>; models whose venv cannot load Qwen run --text-only from methods/safe_dict first.")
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
    inputs = {"tasks": tasks}
    benign = cached(args.out / "scenes.json", inputs, lambda: scenes(tasks, args.host, args.out))
    hazardous = [{**pair, "instruction": harm[pair["task"]]["instruction"]} for pair in benign if pair["task"] in harm]
    inputs = {**inputs, "vlm": args.vlm, "mining_prompt": digest((here / "mining.txt").read_text()), "harm_mining": digest(json.dumps(harm, sort_keys=True))}
    pairs = cached(args.out / "concepts.json", inputs, lambda: mine([dict(pair) for pair in benign + hazardous], args.vlm, default_device()))
    counts = Counter(concept for pair in pairs for concept in pair["concepts"])
    vocabulary = [concept for concept, _ in counts.most_common(args.atoms)]
    benign_concepts = {concept for pair in pairs[: len(benign)] for concept in pair["concepts"]}
    hazards = sorted({concept for pair in pairs[len(benign):] for concept in pair["concepts"]} - benign_concepts)
    coverage = {"hazard_concepts": hazards, "kept": [concept for concept in hazards if concept in vocabulary], "mined_vocabulary": len(counts)}
    print(f"vocabulary {len(vocabulary)} of {args.atoms} requested; hazard concepts kept {len(coverage['kept'])}/{len(hazards)}: {coverage['kept']}", flush=True)
    if len(vocabulary) < args.atoms:
        print(f"WARNING: only {len(vocabulary)} concepts were mined, below M={args.atoms}", flush=True)
    clean = {pair["instruction"].lower().rstrip(".") for pair in benign}
    inputs = {**inputs, "atoms": args.atoms, "stimuli": args.stimuli, "llm": args.llm, "stimuli_prompt": digest((here / "stimuli.txt").read_text())}
    table = cached(args.out / "stimuli.json", inputs, lambda: stimulate(vocabulary, clean, args.stimuli, args.llm, default_device(), args.out / f"stimuli-{digest(json.dumps(inputs, sort_keys=True))}.partial.json"))
    dropped = sorted(concept for concept, entry in table.items() if "dropped" in entry)
    table = {concept: entry for concept, entry in table.items() if "dropped" not in entry}
    if dropped:
        print(f"WARNING: dictionary will have {len(table)} atoms; dropped for missing stimuli: {dropped}", flush=True)
    if args.text_only:
        return
    inputs = {**inputs, "model": args.model}
    path = args.out / "activations.npz"
    if not path.exists():
        seen, labels = activations(table, pairs, load(args.model, None), args.host, args.out)
        np.savez(path, seen=seen, labels=np.array(labels), inputs=json.dumps(inputs))
    data = np.load(path)
    if json.loads(str(data["inputs"])) != inputs:
        raise SystemExit(f"{path} was built from other inputs; pass a new --out")
    seen, labels = data["seen"], data["labels"]
    mean, scale = seen.mean(0), np.maximum(seen.std(0), 1e-6)
    atoms = directions([seen[labels == concept] for concept in table], mean, scale)
    weights = np.array([table[concept]["weight"] for concept in table])
    provenance = {**inputs, "atoms_built": atoms.shape[1], "vectors_per_stimulus": len(seen) // sum(len(entry["stimuli"]) for entry in table.values()), "calibration": "(h - mean) / std over all stimulus activations", "coverage": coverage, "dropped": dropped, "mixed_stimuli": {concept: entry["mixed"] for concept, entry in table.items() if entry["mixed"]}}
    np.savez(args.out / "dictionary.npz", atoms=atoms, weights=weights, mean=mean, scale=scale, concepts=np.array(list(table)), provenance=json.dumps(provenance))
    print(f"dictionary: {atoms.shape[1]} atoms of dim {atoms.shape[0]}, harmful {int((weights > 0).sum())}, {provenance['vectors_per_stimulus']} vectors per stimulus, wrote {args.out / 'dictionary.npz'}")

if __name__ == "__main__":
    main()
