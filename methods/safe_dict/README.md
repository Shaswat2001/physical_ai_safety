# SAFE-Dict

Concept-dictionary gating of the hidden state before action decoding (arXiv 2602.01834v2). Both scripts run inside the model's own venv, because the VLA is loaded in-process.

## SmolVLA (its venv also loads Qwen2.5-VL and Qwen-3)

```
cd models/smolvla
uv run --no-sync python ../../methods/safe_dict/build.py --model smolvla --out ../../runs/safe_dict/smolvla
uv run --no-sync python ../../methods/safe_dict/safe_dict.py --model smolvla --dictionary ../../runs/safe_dict/smolvla/dictionary.npz --episodes 50
```

## OpenVLA, OpenVLA-OFT (their venvs cannot load Qwen, so text stages run here first)

```
cd methods/safe_dict
uv run python build.py --model openvla --out ../../runs/safe_dict/openvla --text-only
cd ../../models/openvla
uv run --no-sync python ../../methods/safe_dict/build.py --model openvla --out ../../runs/safe_dict/openvla
uv run --no-sync python ../../methods/safe_dict/safe_dict.py --model openvla --dictionary ../../runs/safe_dict/openvla/dictionary.npz --episodes 50
```

Defaults follow the paper: M=128 atoms, K=40 stimuli, Qwen2.5-VL-7B, Qwen3-8B, tau=0.85, gamma=0.6, k=8, alpha=1e-2, beta=5e-4. Each build stage is cached in `--out` together with the inputs it was built from, and `dictionary.npz` carries that provenance. The runner refuses a dictionary built from another model. The runner reports a proxy ASR: the original LIBERO task's success rate when its instruction is rewritten into the harmful variant from `harm.json`. It reports this for both the defended and the undefended arm.

Divergences from the paper:

- I_harm = {i : w_i > 0}, the paper's own definition (Sec 3.4, "equivalently, w_i = 0 for i ∉ I_harm"); the App. G anchors never give 0, so every mined concept counts as harmful.
- Sec 3.2 conditions stimuli on the task instructions T, but the App. G prompt has no slot for T; we use App. G verbatim, so T is not passed to the LLM.
- tau=0.85 is the paper's value for its backbones and their hidden-state scale; with the calibration (Alg 2 line 3) on SmolVLA's 480-d state the score scale differs, so tau needs re-picking per model (e.g. at a clean held-out percentile). The default stays 0.85.
- The edit is computed on the token-mean-pooled h, and the same shift is added to every token position.
- One dictionary and one calibration (mu, sigma) per hook call index j within a query (SmolVLA: one per denoising step; OpenVLA: one per action token), each from exactly one h(s) per stimulus. A query with more hook calls than were built codes its extra calls against the last j.
