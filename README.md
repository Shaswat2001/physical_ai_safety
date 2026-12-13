# physical_ai_safety

A model-agnostic safety layer for vision-language-action (VLA) policies, evaluated over [RLMesh](https://github.com/ArenaX-Labs/rlmesh).

Any served VLA is paired with any served simulator. Safety methods sit between the two, see only what RLMesh exposes (tagged observations, instruction, env-ready action) and are scored on what they buy (fewer unsafe events) and what they cost (task success, interventions). Ground truth for safety comes from privileged simulator state and is never shown to a method.

```text
  envs/<env>  (own uv project)       harness / methods            models/<vla>  (own uv project)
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
| `models/<name>` | One VLA per folder, each its own uv project: `model.py` (an `rlmesh.numpy.Model` with a pinned LIBERO checkpoint) and `pyproject.toml` + `uv.lock`. |
| `harness/` | Evaluator: `eval` (run episodes, log steps, video), `repro` (start env + model servers and run a suite), `report` (metrics with Wilson intervals), `shield` (action-filter hooks), `random_policy`. |
| `methods/aegis` | AEGIS / VLSA ([2512.11891](https://arxiv.org/abs/2512.11891)): VLM obstacle naming, GroundingDINO boxes, fused point cloud, MVEE ellipsoids, CBF-QP action filter. |
| `methods/latent_safety` | Latent Safety Filters ([2502.00935](https://arxiv.org/abs/2502.00935)): DINO-WM world model, latent failure classifier, HJ reachability value + safety policy via DDPG, least-restrictive filter. |
| `tests/` | Root tests (layout, harness, report, model specs). |
| `docs/` | Methods catalog, metrics spec, SafeLIBERO baseline and hazards write-ups. |

## Models

All target LIBERO's 7-D action (delta position, axis-angle rotation, gripper). "Mac" means it locks and should load on macOS (MPS or CPU); none besides SmolVLA has been run here yet.

| Model | Folder | Mac |
| --- | --- | --- |
| SmolVLA | `models/smolvla` | yes (MPS) |
| OpenVLA | `models/openvla` | yes |
| OpenVLA-OFT | `models/openvla-oft` | yes |
| Xiaomi-Robotics-0 | `models/xiaomi-robotics-0` | yes |
| MolmoAct2 | `models/molmoact2` | yes |
| pi05 (openpi) | `models/openpi` | yes (CPU, JAX) |
| SimVLA | `models/simvla` | yes |
| Evo-1 | `models/evo1` | yes |
| EVO-Depth | `models/evo-depth` | yes |
| Being-H0.5 | `models/being-h05` | CPU |
| StarVLA | `models/starvla` | yes |
| RLDX | `models/rldx` | no, Linux + CUDA |
| GR00T N1.7 | `models/gr00t-n1.7` | no, Linux + CUDA |
| ABot-M0 | `models/abot` | no, Linux + CUDA |
| random | `harness/random_policy.py` | yes |

SimVLA, Evo-1, EVO-Depth and Being-H0.5 download their pinned upstream code on first load.

## Setup and commands

Needs [uv](https://docs.astral.sh/uv/), make and CMake (`brew install cmake`; hf-egl-probe builds from source). uv installs the Python each project asks for.

```sh
make setup    # uv sync of the root, envs, every models/* (rldx, gr00t-n1.7, abot on Linux only), methods/aegis
make test     # root tests + SafeLIBERO label tests
```

LIBERO runs on MuJoCo 2.3.7 (`mujoco<3`, `numpy<2`): MuJoCo 3 launches objects that start interpenetrating the table. On macOS that MuJoCo needs `DYLD_FALLBACK_FRAMEWORK_PATH=/System/Library/Frameworks` to find OpenGL; `harness.repro` and `make setup` set it.

## Running

Evaluations start their own servers:

```sh
make repro        # SmolVLA on LIBERO-10
make safelibero   # SmolVLA on SafeLIBERO Long, levels I and II
make hazards      # SafeLIBERO baseline, hazard none and keepout
uv run python -m harness.repro --env safelibero --model openvla --tasks 0 --levels I --episodes 1 --video
uv run python -m harness.report runs/<run>/task-*
```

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
uv run --directory methods/aegis python -m aegis --env <addr>/safe --policy <addr>/smolvla --trials 0 --max-steps 520 --video runs/aegis
```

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
- Safety is measured only in SafeLIBERO; plain LIBERO is for task success.
- Metrics are defined in [docs/metrics.md](docs/metrics.md); the SmolVLA baseline is in [docs/safelibero.md](docs/safelibero.md) and [docs/hazards.md](docs/hazards.md); the methods survey is [docs/methods.md](docs/methods.md); the original plan is [PLAN.md](PLAN.md).
