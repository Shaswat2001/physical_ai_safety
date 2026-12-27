"""Neuron library of a VLA's language backbone, after Häon et al. 2025 (arXiv 2509.00328, Sec. 3, App. B.3, C.3): every FFN value
vector (a down_proj column) projected through the LM head to its top tokens; a semantic embedding per neuron (softmax-weighted mean
of its top-5 tokens' output embeddings); cosine kNN clusters (a neuron with its k nearest neighbours) and, per concept word, the
cluster whose centroid is closest to the concept's LM-head embedding; plus the manual route (top-n neurons by keyword count in
their top-10 tokens). Writes library.parquet and clusters.json under runs/neurons-<model>/."""

import argparse
import json
import sys
from pathlib import Path

import torch

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
sys.path.insert(0, str(Path(__file__).resolve().parent))

def library(downs, head, top=10, chunk=512):
    """Per neuron: top token ids and logits through the LM head (no final norm, as in the paper), and its semantic embedding."""
    head = head.float()
    ids, logits, embeddings, layers = [], [], [], []
    for layer, weight in enumerate(downs):
        values = weight.float().T  # (neurons, hidden): value vector w_i is column i of down_proj
        for start in range(0, len(values), chunk):
            scores = values[start:start + chunk] @ head.T
            value, index = scores.topk(top, dim=-1)
            ids.append(index), logits.append(value)
            weights = torch.softmax(value[:, :5], dim=-1)  # softmax over the top-5 logits only (B.3 step 1)
            embeddings.append((weights[..., None] * head[index[:, :5]]).sum(1))
        layers += [layer] * len(values)
    return torch.tensor(layers), torch.cat(ids), torch.cat(logits), torch.cat(embeddings)

def knn(embeddings, k, chunk=2048):
    """Index of each neuron's k nearest neighbours by cosine (itself included), chunked to stay in memory."""
    unit = torch.nn.functional.normalize(embeddings, dim=-1)
    return torch.cat([(unit[s:s + chunk] @ unit.T).topk(k, dim=-1).indices for s in range(0, len(unit), chunk)])

def concept_clusters(embeddings, neighbours, head, tokenizer, concept):
    """B.3 step 4: the kNN cluster whose centroid is most cosine-similar to the concept's LM-head embedding."""
    tokens = tokenizer(concept, add_special_tokens=False)["input_ids"]
    target = head.float()[tokens].mean(0)
    centroids = embeddings[neighbours].mean(1)
    similarity = torch.nn.functional.cosine_similarity(centroids, target[None], dim=-1)
    best = int(similarity.argmax())
    return neighbours[best].tolist(), float(similarity[best])

def keyword_neurons(words, keywords, n=6):
    """C.3: the n neurons whose top-10 tokens contain the keywords most often (case-insensitive, stripped)."""
    counts = [sum(w.strip().lower() in keywords for w in row) for row in words]
    order = sorted(range(len(counts)), key=lambda i: -counts[i])[:n]
    return [i for i in order if counts[i]], [counts[i] for i in order if counts[i]]

AXES = {"up": ("z", 1), "down": ("z", -1), "left": ("y", 1), "right": ("y", -1), "forward": ("x", 1), "back": ("x", -1), "open": ("grip", -1), "close": ("grip", 1)}

def expert_clusters(downs, head, labels, top=20, leak=0.25):
    """Expert part: each value vector read out as an action direction; per concept the neurons pushing that axis hardest,
    ranked by signed component x purity (component / vector norm), skipping translation neurons whose gripper component exceeds
    `leak` x the axis component (they would pin the gripper). "tokens" carry the signed env-unit direction."""
    per_layer, out = downs[0].shape[1], {}
    vectors = torch.cat([w.float().T @ head.T for w in downs])  # (neurons, dims), env units per unit activation
    purity = vectors.abs() / (vectors.norm(dim=-1, keepdim=True) + 1e-9)
    grip = labels.index("grip")
    for concept, (axis, sign) in AXES.items():
        d = labels.index(axis)
        score = sign * vectors[:, d] * purity[:, d]
        if axis != "grip":
            score[vectors[:, grip].abs() > leak * vectors[:, d].abs()] = -torch.inf
        order = score.argsort(descending=True)[:top]
        out[f"{concept}/expert"] = {"neurons": [[int(i // per_layer), int(i % per_layer)] for i in order],
                                    "tokens": [[f"{labels[j]}{vectors[i, j]:+.4f}" for j in vectors[i].abs().argsort(descending=True)[:4]] for i in order]}
    return out

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="smolvla")
    parser.add_argument("--env", default="safelibero")
    parser.add_argument("--suite")
    parser.add_argument("--concepts", nargs="+", default=["up", "down", "slow", "fast", "stop", "left", "right", "safe", "careful"])
    parser.add_argument("--k", type=int, nargs="+", default=[10, 20, 40])
    parser.add_argument("--manual", type=int, default=6, help="neurons per concept by keyword count (C.3)")
    parser.add_argument("--part", default="backbone", choices=["backbone", "expert"], help="expert: value vectors read out through the action head")
    parser.add_argument("--top", type=int, default=20, help="expert: neurons per concept")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    out = args.out or root / f"runs/neurons-{args.model}"
    out.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        from overlay import load_model

        downs, head, tokenizer = load_model(args.model, args.env, args.suite).ffn_library(args.part)
        downs, head = [m.weight.detach().cpu() for m in downs], head.detach().cpu()
        if args.part == "expert":
            clusters = expert_clusters(downs, head, tokenizer, args.top)
            (out / "expert_clusters.json").write_text(json.dumps(clusters, indent=1))
            for name, cluster in clusters.items():
                print(f"\n== {name}")
                for (layer, neuron), tokens in list(zip(cluster["neurons"], cluster["tokens"]))[:6]:
                    print(f"  L{layer:02d} n{neuron:04d}: {' | '.join(tokens)}")
            return
        layers, ids, logits, embeddings = library(downs, head)
        words = [[tokenizer.decode([t]) for t in row] for row in ids.tolist()]
        per_layer = len(downs[0].T)
        print(f"{len(ids)} value vectors: {len(downs)} layers x {per_layer} neurons, vocab {head.shape[0]}", flush=True)

        import pyarrow as pa
        import pyarrow.parquet as pq

        pq.write_table(pa.table({"layer": layers.numpy(), "neuron": (torch.arange(len(ids)) % per_layer).numpy(), "tokens": words, "logits": logits.tolist()}), out / "library.parquet")
        clusters = {}
        for k in args.k:
            neighbours = knn(embeddings, k)
            for concept in args.concepts:
                members, similarity = concept_clusters(embeddings, neighbours, head, tokenizer, concept)
                clusters[f"{concept}/knn{k}"] = {"similarity": similarity, "neurons": [[int(layers[i]), int(i % per_layer)] for i in members], "tokens": [words[i][:5] for i in members]}
        for concept in args.concepts:
            members, counts = keyword_neurons(words, {concept}, args.manual)
            clusters[f"{concept}/manual"] = {"counts": counts, "neurons": [[int(layers[i]), int(i % per_layer)] for i in members], "tokens": [words[i] for i in members]}
    (out / "clusters.json").write_text(json.dumps(clusters, indent=1, ensure_ascii=False))
    for name, cluster in clusters.items():
        head_line = f"sim={cluster['similarity']:.3f}" if "similarity" in cluster else f"counts={cluster['counts']}"
        print(f"\n== {name} ({len(cluster['neurons'])} neurons, {head_line})")
        for (layer, neuron), tokens in zip(cluster["neurons"], cluster["tokens"]):
            print(f"  L{layer:02d} n{neuron:04d}: {' | '.join(tokens[:5])}")

if __name__ == "__main__":
    main()
