import argparse
import hashlib
import inspect
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from rlmesh import RunHooks

from safe_dict import Instruct, loadable, root, save
from sparse import Recorder, dictionaries

here = Path(__file__).resolve().parent

class Grab(RunHooks):
    def transform_observation(self, observation, *, episode, step):
        if step == 0:
            self.observation = observation

def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()[:16]

def cached(path, inputs, make):
    if path.exists():
        stored = json.loads(path.read_text())
        if stored["inputs"] != inputs:
            raise SystemExit(f"{path} was built from other inputs; pass a new --out")
        return stored["value"]
    value = make()
    save(path, json.dumps({"inputs": inputs, "value": value}, indent=1))
    return value

def serving(task, host, out):
    from harness import repro

    suite, index = task.split("/")
    name = f"libero-{suite}-{index}"
    return f"{host}/{name}", repro.serve("libero", ["--address", host, "--name", name, "--kwargs-json", json.dumps({"task_suite": suite, "task_id": int(index)})], out / f"{name}.log")

def scenes(tasks, host, out, trial):
    from PIL import Image
    from harness import repro
    from harness.random_policy import RandomPolicy

    pairs = []
    for task in tasks:
        address, server = serving(task, host, out)
        try:
            grab = Grab()
            RandomPolicy().run(address, episodes=1, max_episode_steps=1, trial_index_base=trial, hooks=[grab])
        finally:
            repro.stop(server)
        path = out / f"{task.replace('/', '-')}.png"
        Image.fromarray(np.asarray(grab.observation["agentview_image"])[::-1]).save(path)
        pairs.append({"task": task, "trial": trial, "image": str(path), "instruction": str(grab.observation["instruction"])})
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

def valid(sentences, concept, vocabulary, clean, k):
    kept = []
    for sentence in sentences:
        sentence = sentence.strip().strip("*").strip()
        rest = re.sub(rf"\b{re.escape(concept)}(e?s)?\b", "|", sentence.lower())
        alone = rest != sentence.lower() and not any(mentions(rest, other) or mentions(other, concept) and mentions(sentence, other) for other in vocabulary if other != concept)
        if alone and len(sentence.split()) >= 4 and sentence.endswith((".", "!", "?")) and sentence.lower().rstrip(".") not in clean and sentence not in kept and "harmful score" not in sentence.lower():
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
        kept = valid(pool, concept, vocabulary, clean, k)
        if not kept or weight is None:
            print(f"WARNING: dropped {concept!r}: {len(kept)} of {k} valid stimuli, harmful score {weight}, after {attempts} attempts", flush=True)
            table[concept] = {"dropped": len(kept)}
            save(progress, json.dumps(table))
            continue
        table[concept] = {"weight": weight, "stimuli": kept}
        save(progress, json.dumps(table))
        print(f"stimuli {concept!r}: w={weight} n={len(kept)}" + (f" WARNING: only {len(kept)} of {k} valid stimuli after {attempts} attempts" if len(kept) < k else ""), flush=True)
    return table

def activations(table, pairs, model, host, out):
    from harness import repro

    jobs = {}
    for concept, entry in table.items():
        sources = sorted({(pair["task"], pair["trial"]) for pair in pairs if concept in pair["concepts"]})
        for index, text in enumerate(entry["stimuli"]):
            jobs.setdefault(sources[index % len(sources)], []).append((concept, text))
    model.intervene = recorder = Recorder()
    for (task, trial), batch in jobs.items():
        address, server = serving(task, host, out)
        try:
            for concept, text in batch:
                recorder.label = concept
                model.run(address, episodes=1, max_episode_steps=1, trial_index_base=trial, hooks=[Instruct([text])])
        finally:
            repro.stop(server)
    return np.stack(recorder.seen), recorder.labels, recorder.calls

def covered(calls, table, path):
    counts = np.bincount(calls)
    if (counts != sum(len(entry["stimuli"]) for entry in table.values())).any():
        raise SystemExit(f"hook calls per query differ across stimuli: vectors per call index {counts.tolist()}; delete {path} to re-extract")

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
    inputs = {"tasks": tasks, "trial": 0}
    benign = cached(args.out / "scenes.json", inputs, lambda: scenes(tasks, args.host, args.out, inputs["trial"]))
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
    if not table:
        raise SystemExit("no concept has valid stimuli; nothing to build")
    if args.text_only:
        return
    model_class, kwargs = loadable(args.model, None)
    inputs = {**inputs, "model": args.model, "checkpoint": digest(f"{model_class.__module__}.{model_class.__name__}{inspect.signature(model_class.load)}{json.dumps(kwargs, sort_keys=True)}"), "data": digest(json.dumps([table, pairs], sort_keys=True))}
    path = args.out / "activations.npz"
    if not path.exists():
        seen, labels, calls = activations(table, pairs, model_class.from_config(**kwargs), args.host, args.out)
        covered(calls, table, path)
        save(path, {"seen": seen, "labels": np.array(labels), "calls": np.array(calls), "inputs": json.dumps(inputs)})
    data = np.load(path)
    if json.loads(str(data["inputs"])) != inputs:
        raise SystemExit(f"{path} was built from other inputs; pass a new --out")
    seen, labels, calls = data["seen"], data["labels"], data["calls"]
    covered(calls, table, path)
    atoms, mean, scale = dictionaries(seen, labels, calls, list(table))
    weights = np.array([table[concept]["weight"] for concept in table])
    provenance = {**inputs, "atoms_built": atoms.shape[2], "calls_per_query": len(atoms), "calibration": "(h - mean_j) / std_j over the stimulus activations of hook call j", "coverage": coverage, "dropped": dropped, "stimuli_per_concept": {concept: len(entry["stimuli"]) for concept, entry in table.items()}}
    save(args.out / "dictionary.npz", {"atoms": atoms, "weights": weights, "mean": mean, "scale": scale, "concepts": np.array(list(table)), "provenance": json.dumps(provenance)})
    print(f"dictionary: {len(atoms)} call indices x {atoms.shape[2]} atoms of dim {atoms.shape[1]}, harmful {int((weights > 0).sum())}, wrote {args.out / 'dictionary.npz'}")

if __name__ == "__main__":
    main()
