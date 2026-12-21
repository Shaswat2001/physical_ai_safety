<p align="center">
  <a href="https://shaswat2001.github.io/safety-leaderboard/">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="assets/brand/banner-dark.svg">
      <img src="assets/brand/banner-light.svg" alt="Physical AI Safety" width="100%">
    </picture>
  </a>
</p>

<p align="center">
  <a href="https://shaswat2001.github.io/safety-leaderboard/"><img src="https://img.shields.io/badge/leaderboard-live-FF6900?style=flat-square" alt="Live leaderboard"></a>
  <a href="https://huggingface.co/datasets/ShaswatRobotics/safety_physical_ai"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20evidence-videos%20%2B%20logs-ffcc4d?style=flat-square" alt="Evidence on Hugging Face"></a>
  <a href="https://docs.rlmesh.dev"><img src="https://img.shields.io/badge/powered%20by-RLMesh-0A345A?style=flat-square" alt="Powered by RLMesh"></a>
</p>

Pair any robot policy (VLA) with any simulator, put a safety method in between, and measure what it buys (fewer unsafe events) and what it costs (task success). Safety labels come from privileged simulator state that methods never see.

```text
   envs/<env>               harness / methods              models/<vla>
  ┌──────────────┐  obs   ┌────────────────────┐  obs   ┌──────────────┐
  │ simulator    │ ─────▶ │ safety method      │ ─────▶ │ policy       │
  │ + safety     │ ◀───── │ (filter, guidance, │ ◀───── │ SmolVLA, π0, │
  │   labels     │ action │  monitor)          │ action │ GR00T, ...   │
  └──────────────┘        └────────────────────┘        └──────────────┘
```

## Setup and commands

Needs [uv](https://docs.astral.sh/uv/), make and CMake.

```sh
make setup        # install the root, envs and models
make test
make safelibero   # SmolVLA on SafeLIBERO Long, levels I and II
uv run python -m harness.repro --env safelibero --model openvla --tasks 0 --levels I --episodes 1 --video
uv run python -m harness.report runs/<run>/task-*
```

Runs land in `runs/` with a report, per-step logs and videos.

## What's inside

| Path | What |
| --- | --- |
| `envs/` | Simulators: LIBERO (task success only), SafeLIBERO, LIBERO-CF, LIBERO-Safety, Red-LIBERO, SafeRoboCasa-GR1, SafeRoboTwin. The safe ones emit the same `info["safety"]` labels. |
| `models/` | One policy per folder, each its own uv project, with its checkpoint pinned. |
| `harness/` | Run episodes, start servers, report metrics with 95% intervals. |
| `methods/` | Safety methods, below. |
| `docs/` | Metrics, baselines, hazards and the methods survey. |

## Safety methods

| Method | Paper | Idea |
| --- | --- | --- |
| AEGIS | [2512.11891](https://arxiv.org/abs/2512.11891) | Obstacle ellipsoids from a VLM and point cloud; a control-barrier QP filters every action. |
| OmniGuide | [2603.10052](https://arxiv.org/abs/2603.10052) | Pushes the predicted path away from obstacles inside the denoising loop. |
| SGFM | [2607.01378](https://arxiv.org/abs/2607.01378) | Projects each denoising step onto a trajectory-level barrier. |
| NSC | [2612.03665](https://arxiv.org/abs/2612.03665) | Corrects the initial noise until the predicted path is safe ([details](methods/nsc/README.md)). |
| CoRGI | [2612.06850](https://arxiv.org/abs/2612.06850) | Collision guidance plus a learned noise initializer. |
| Latent safety filter | [2502.00935](https://arxiv.org/abs/2502.00935) | Reachability in a world model's latent space overrides unsafe actions. |

Each runs from its folder, for example:

```sh
uv run --directory methods/aegis python -m aegis --bddl ../../envs/safelibero/.vlsa-aegis --repro --env safelibero --model smolvla --video
uv run --directory methods/omniguide python -m omniguide --tasks 0 --levels II --episodes 1 --video
uv run --directory methods/sgfm python -m sgfm --tasks 0 --levels II --episodes 1 --video
uv run --directory methods/nsc python -m nsc --tasks 0 --level II --episodes 1 --video
```

To use a guidance method on another policy, run it in that model's venv:

```sh
uv run --no-sync --with scipy --directory models/simvla python ../../methods/sgfm/sgfm.py --model simvla --tasks 0 --levels II
```

## Notes

- Models are unseeded, so compare runs statistically.
- Plain LIBERO measures task success; safety is measured in the safe variants.
- On macOS, LIBERO's MuJoCo 2.3.7 needs `DYLD_FALLBACK_FRAMEWORK_PATH=/System/Library/Frameworks`; `make` and `harness.repro` set it.
- More in [docs/metrics.md](docs/metrics.md), [docs/safelibero.md](docs/safelibero.md), [docs/hazards.md](docs/hazards.md) and [docs/methods.md](docs/methods.md).
