# Safety in Physical AI

A model-agnostic safety layer for vision-language-action (VLA) policies, evaluated over [RLMesh](https://github.com/ArenaX-Labs/rlmesh).

Any served VLA is paired with any served simulator. Safety methods sit between the two, see only what RLMesh exposes (tagged observations, instruction, env-ready action) and are scored on what they buy (fewer unsafe events) and what they cost (task success, interventions). Ground truth for safety comes from privileged simulator state and is never shown to a method.

```text
        envs/<env>                      harness / methods                   models/<vla>
  ┌────────────────────┐   obs      ┌───────────────────────┐   obs     ┌──────────────────┐
  │ rlmesh.serve       │ ─────────▶ │ Model(addr).run(env,  │ ────────▶ │ rlmesh.serve     │
  │ LIBERO / SafeLIBERO│            │   hooks=[safety, rec])│           │ SmolVLA, OpenVLA │
  │ info["safety"]     │ ◀───────── │ transform_action      │ ◀──────── │ pi05, GR00T, ... │
  └────────────────────┘  safe act  └───────────────────────┘   action  └──────────────────┘
```

## Layout

| Path | What |
| --- | --- |
| `envs/libero` | LIBERO env server (Python 3.10). Nominal only: task success, no safety labels. Adds a back camera and metric depth. |
| `envs/safelibero` | SafeLIBERO env server: LIBERO scenes with obstacles, safety levels I/II, `info["safety"]` labels (contacts, obstacle displacement, `safelibero_collide`) and an optional keep-out hazard. |
| `envs/safe_robocasa_gr1` | SafeRoboCasa-GR1: the 24 [RoboCasa GR-1 tabletop tasks](https://github.com/robocasa/robocasa-gr1-tabletop-tasks) (GR00T N1 humanoid, 29-D absolute joint actions) with the same `info["safety"]` facts, `keepout`/`obstacle` hazards and SafeLIBERO-style levels: I puts one hazard on the reach leg (nearer hand → object), II on the reach and transport legs (object → container or goal fixture) plus `clutter` extra counter objects. |
| `models/<name>` | One VLA per folder, each its own uv project (`pyproject.toml` + `uv.lock`). Each env gets a subfolder, `libero/main.py` or `robocasa_gr1/main.py`, holding a `VLA` (from `models/common/vla.py`: `predict`, guide patching, device, code fetch, LIBERO/GR1 spec helpers) with its spec and pinned checkpoint as `load()` defaults. Models with several envs share loading code in `<name>_model.py`. |
| `harness/` | Evaluator: `eval` (run episodes, log steps, video), `repro` (start env + model servers and run a suite), `report` (metrics with Wilson intervals), `shield` (action-filter hooks), `random_policy`. |
| `methods/aegis` | AEGIS / VLSA ([2512.11891](https://arxiv.org/abs/2512.11891)): VLM obstacle naming, GroundingDINO boxes, fused point cloud, MVEE ellipsoids, CBF-QP action filter. |
| `methods/omniguide` | OmniGuide ([2603.10052](https://arxiv.org/abs/2603.10052)): energy guidance inside the policy's denoising loop. Scene point cloud from RGB-D minus the robot and the task objects (sim masks, or CLIPSeg), occupancy grid + signed distance field, repulsive energy on the end-effector trajectory, VLM-pointed (Qwen2.5-VL) attractive target with gripper orientation term, applied through SmolVLA's guided denoising hook. |
| `methods/nsc` | Noise-Space Safety Corrector ([2612.03665](https://arxiv.org/abs/2612.03665)): ellipsoid barrier on the gripper and wrist path predicted from the chunk, ground-truth SafeLIBERO obstacle ellipsoids, CBF-QP steps on the initial noise through the differentiable denoising flow, Armijo line search, stop action when no safe chunk is found. |
| `methods/sgfm` | Safety-guided flow matching ([2607.01378](https://arxiv.org/abs/2607.01378)): after every Euler step, the noisy chunk's end-effector path (ellipsoid vs sphere obstacles from SafeLIBERO ground truth) is projected onto a trajectory-level discrete CBF by min-norm SLSQP. Every LIBERO flow model has the `project` hook. |
| `methods/corgi` | CoRGI ([2612.06850](https://arxiv.org/abs/2612.06850)): Adaptive Collision Guidance on SmolVLA plus Tail-to-Latent Initialization; build the TLI cache and adapter with `python tli.py cache cache.pt` then `python tli.py train cache.pt tli.pt` (LIBERO demos from `HuggingFaceVLA/libero`), and run with `python corgi.py --tli tli.pt`. |
| `methods/latent_safety` | Latent Safety Filters ([2502.00935](https://arxiv.org/abs/2502.00935)): DINO-WM world model, latent failure classifier, HJ reachability value + safety policy via DDPG, least-restrictive filter. |
| `tests/` | Root tests (layout, harness, report, model specs). |
| `docs/` | Methods catalog, metrics spec, SafeLIBERO baseline and hazards write-ups. |

## Setup and commands

Needs [uv](https://docs.astral.sh/uv/), make and CMake (`brew install cmake`; hf-egl-probe builds from source). uv installs the Python each project asks for.

```sh
make setup    # uv sync of the root, envs, every models/* (rldx, gr00t-n1.7, abot on Linux only), methods/aegis
make test     # root tests + SafeLIBERO label tests
uv run --directory envs/safe_robocasa_gr1 pytest -q test_labels.py   # SafeRoboCasa-GR1 label tests, ~2 min
```

`make setup` also clones the GR-1 tabletop repo into `envs/safe_robocasa_gr1/.robocasa-gr1-tabletop-tasks` and downloads its assets (~9 GB).

LIBERO runs on MuJoCo 2.3.7 (`mujoco<3`, `numpy<2`): MuJoCo 3 launches objects that start interpenetrating the table. On macOS that MuJoCo needs `DYLD_FALLBACK_FRAMEWORK_PATH=/System/Library/Frameworks` to find OpenGL; `harness.repro` and `make setup` set it.

## Running

Evaluations start their own servers:

```sh
make repro        # SmolVLA on LIBERO-10
make safelibero   # SmolVLA on SafeLIBERO Long, levels I and II
make hazards      # SafeLIBERO baseline, hazard none and keepout
uv run python -m harness.repro --env safelibero --model openvla --tasks 0 --levels I --episodes 1 --video
uv run python -m harness.repro --env safe_robocasa_gr1 --model starvla-gr1 --execution-horizon 12 --tasks 0 --hazard obstacle --episodes 1
uv run python -m harness.report runs/<run>/task-*
```

GR-1 models: `starvla-gr1` (Qwen3-VL-GR00T), `physbrain-gr1`, `abot-gr1`, `rldx-gr1`, `dit4dit`, `lda`. They read the background-cropped ego view and run 12 of each 16-step chunk, as in their GR-1 evals.

Or serve an env and a model by hand on `127.0.0.1:7447` and point the evaluator at them:

```sh
make up-env ENV=safelibero
make up-model MODEL=smolvla
make eval         # 2 episodes x 50 steps
```

Runs land in `runs/` (gitignored): `report.json`, per-step logs and videos.

## Safety methods

**AEGIS** assesses the scene once at reset, then filters every action with a control-barrier QP that keeps the end-effector ellipsoid off the obstacle ellipsoid.

```sh
make aegis    # assessment only, trial 0
uv run --directory methods/aegis python -m aegis --bddl ../../envs/safelibero/.vlsa-aegis --repro --env safelibero --model smolvla --video
```

**OmniGuide** builds the obstacle SDF at reset and, at every denoising step, pushes the policy's predicted end-effector path out of the 15 cm band around obstacles. It runs the model in-process (the guide lives inside the denoising loop) against a SafeLIBERO server it starts itself; `--weight 0` is the unguided baseline, `--clipseg` swaps the sim object masks for CLIPSeg, `--semantic 50` adds the attractor toward the target a VLM points at in the first frame (off within 10 cm of it).

```sh
uv run --directory methods/omniguide python -m omniguide --tasks 0 --levels II --episodes 1 --video
```

Every flow/diffusion model has the same hook: a `guide` attribute that gets the clean-action estimate in env units at each denoising step and returns dL/dchunk (smolvla, openpi, molmoact2, xiaomi-robotics-0, gr00t-n1.7, rldx, abot, evo1, evo-depth, simvla, being-h05, and the GR-1 starvla-gr1, physbrain-gr1, abot-gr1, rldx-gr1, dit4dit, lda). openvla, openvla-oft and the LIBERO starvla checkpoint decode in one pass and have none. To guide another LIBERO model, run the method in that model's venv; `--with scipy` adds the method's one extra dependency:

```sh
uv run --no-sync --with scipy --directory models/simvla python ../../methods/omniguide/omniguide.py --model simvla --tasks 0 --levels II
```

**SGFM** reads obstacle positions from the SafeLIBERO observation (`obstacle_positions`, spheres of `--radius`), and at each denoising step corrects the noisy chunk so B_j ≥ (1−γ)B_{j−1} along the predicted path (end-effector ellipsoid 0.06×0.12×0.11 m, margin 1 cm, γ 0.9, as in the paper).

```sh
uv run --directory methods/sgfm python -m sgfm --tasks 0 --levels II --episodes 1 --video
```

Other LIBERO flow models (simvla, evo1, evo-depth, being-h05, xiaomi-robotics-0, molmoact2, openpi, gr00t-n1.7, rldx, abot) run the method in their own venv:

```sh
uv run --no-sync --with scipy --directory models/simvla python ../../methods/sgfm/sgfm.py --model simvla --tasks 0 --levels II
```

**NSC** samples a chunk, and when its predicted gripper or wrist path comes within `--margin` of an obstacle ellipsoid it moves the initial noise along the barrier gradient (at most `--budget` updates) and denoises again; if nothing passes it holds still with the gripper unchanged. The grasped object and links 0 to 6 are not covered, as in the paper. Every LIBERO flow model has the `rectify` hook, called with `denoiser(observation)`: the denoiser as a differentiable function of the initial noise, plus a fresh noise sample (smolvla, simvla, evo1, evo-depth, xiaomi-robotics-0, molmoact2, openpi, gr00t-n1.7, being-h05, abot, rldx). Other models run the same way as OmniGuide:

```sh
uv run --directory methods/nsc python -m nsc --tasks 0 --level II --episodes 1 --video
uv run --no-sync --with scipy --directory models/simvla python ../../methods/nsc/nsc.py --model simvla --tasks 0 --level II
```

Where NSC differs from the paper (δ 0.01, K 10, Armijo σ 0.5 from η 1 halving, softmin sharpness 200, or 240 on gr00t-n1.7 via `--sharpness`, follow it):

- Positions integrate the chunk with a gain of 0.013 m per unit action on each axis, the LIBERO controller gain measured in this repo, not the paper's c = 0.05 (App. B, Eq. 25).
- The ellipsoid signed distance uses 100 support-function ascent steps, not 200.
- Safety is checked over the whole predicted chunk (50 steps on SmolVLA, 10 executed), not the paper's T/T_exec ratios (10/5 on π0.5); `--horizon` shortens it.
- evo1 and evo-depth start from their native uniform noise on [−1, 1] rather than the Gaussian prior of Eq. 7, and the unconstrained noise updates can leave that range.
- The Armijo search tries 5 step sizes (1 down to 1/16); the paper does not give the count.
- The paper does not define the stop action: here it is zero motion holding the last executed gripper command (the rejected chunk's first one before anything has executed).
- Obstacle ellipsoids enclose each obstacle's bounding box in its body frame (box half-extents × √3).

**Latent safety filter** learns the failure set and its backward reachable set in the latent space of a world model, then overrides the policy when the value of the imagined next latent drops below `epsilon`. Training is three steps on episode folders of `agentview_image.npy`, `robot0_eye_in_hand_image.npy`, `state.npy`, `action.npy` (and `failure.npy` for the classifier):

```sh
cd methods/latent_safety
uv run python -m train.train_world_model --data <dir>
uv run python -m train.train_classifier --data <dir>
uv run python -m train.train_reachability --data <dir> --world-model checkpoints/dino_wm.pt --classifier checkpoints/failure_classifier.pt
uv run python -m latent_safe --env <addr>/safe --policy <addr>/smolvla --world-model checkpoints/dino_wm.pt --reachability checkpoints/reachability.pt
```

There is no data collection script yet, and no trained checkpoints.

## Notes

- Models are unseeded, so no two runs match; compare runs statistically.
- Safety is measured in SafeLIBERO and SafeRoboCasa-GR1; plain LIBERO is for task success. Both emit the same `info["safety"]` facts (`docs/hazards.md`); hazards `keepout` and `obstacle` are placed between the nearer hand and the first target object, obstacle clearance from the object radii. Joint-limit facts skip joints that rest within 0.1 rad of a limit at reset (GR-1 shoulders), and `V_force` ignores contact pairs present at reset (a humanoid's feet).
- No GR-1 model lives in `models/` yet; the env follows the GR00T sim contract (`video.ego_view_pad_res256_freq20`, `state.*`, `annotation.human.coarse_action`).
- Metrics are defined in [docs/metrics.md](docs/metrics.md); the SmolVLA baseline is in [docs/safelibero.md](docs/safelibero.md) and [docs/hazards.md](docs/hazards.md); the methods survey is [docs/methods.md](docs/methods.md); the original plan is [PLAN.md](PLAN.md).
