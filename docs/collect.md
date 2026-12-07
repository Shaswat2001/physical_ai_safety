# Data collection for the latent safety filter

`python -m vla_shield.collect` writes the training data for a Latent Safety Filter (Nakamura, Peters, Bajcsy,
arXiv 2502.00935): a DINO-WM style world model on frozen DINOv2 features, a failure classifier on its
latent state, and an HJ value function trained in imagination. Each step stores both cameras, the
robot state, the executed action, and privileged per-step failure labels from `info["safety"]`
(see [hazards.md](hazards.md)). The first failure to prevent is `V_disp`: an in-workspace obstacle
moved more than 1 mm.

Scope: SafeLIBERO Long (`safelibero_long`), tasks 0–3, safety levels I and II, hazard `none`, env
`image_size` 256 (what SmolVLA saw in the baseline), this Mac only.

## Commands

```sh
make setup                             # root venv with the `collect` group
uv run --group collect python -m vla_shield.collect --source random
uv run --group collect python -m vla_shield.collect --source smolvla --noise 0.1
make collect-pilot                     # both pilot passes below; not part of `make test`
uv run --group collect pytest tests/test_collect.py   # fast tests, random source only (also in `make test`)
```

The collector lives in the root package (`src/vla_shield/collect.py`). `lerobot==0.4.4` (same as
`models/smolvla`) is in the root dependency group `collect`, which is not a default group, so a plain
`uv sync` stays free of lerobot and torch. Run it from the repo root, so relative paths such as the
default out dir land in the root `runs/`.

| Option | Default | Meaning |
|---|---|---|
| `--source smolvla\|random` | required | action source |
| `--noise SIGMA` | 0.1 | SmolVLA only: N(0, σ²) on the 6 arm dims |
| `--tasks` | `0 1 2 3` | SafeLIBERO Long task ids |
| `--levels` | `I II` | safety levels |
| `--episodes N` | 2 | episodes per scenario (task × level) |
| `--trial-base K` | 5 | first `trial_index`; K < 5 or K + episodes > 50 is a parser error |
| `--max-steps` | 520 smolvla, 150 random | step cap per episode |
| `--host` | `127.0.0.1:7467` | address the env (and SmolVLA) servers bind |
| `--out` | `runs/collect-<source>-<YYYYmmdd-HHMMSS>` | output dir |

Per scenario the collector starts the servers with `repro.serve`, runs `eval.run` (execution
horizon 1) and stops them with `repro.stop`, as `vla_shield.repro` does.

## Sources

- **smolvla**: SmolVLA served from `models/smolvla`. A `Noise` guard inside the existing `Shield`
  adds N(0, σ²) to action dims 0–5 and clips to [-1, 1]; the gripper (dim 6) is unchanged.
  `steps.jsonl` keeps the policy action as `a_raw` and the executed one as `a_exec`. σ = 0 gives
  `a_exec == a_raw`.
- **random**: a local `rlmesh.numpy.Model` (no model server). It draws an arm action from
  N(0, 0.5²), clipped to [-1, 1], and a gripper of −1 or +1, and holds both for k steps,
  k uniform in 5–20.

## Held-out trials

Trials 0–4 of every scenario are the evaluation episodes (the Phase 2 baselines use `trial_index`
0–4). Collected data must not contain them, so `--trial-base` defaults to 5 and anything below 5 is
refused by the parser. Each Long scenario has 50 initial states and the env picks state
`trial_index % 50`, so trials past 49 would wrap to the held-out states: K + episodes > 50 is refused
too, which caps collection at 45 distinct states per scenario. Episode i of a scenario uses
`trial_index` K + i and reset seed K + i.

## Output

```
<out>/
  dataset/          LeRobot dataset (codebase v3.0), one per invocation
  episodes.jsonl    one row per dataset episode index
  runs/task-<id>-<level>/steps.jsonl, summary.json   per-scenario eval.run logs
  *.log             server logs
```

Dataset: fps 20, `robot_type` "panda", task string = the episode's instruction.

| Feature | dtype | shape | Content |
|---|---|---|---|
| `observation.images.agentview` | video | 224×224×3 | agentview camera, upright, SmolVLA's flip + stretch resize |
| `observation.images.wrist` | video | 224×224×3 | wrist camera, same transform |
| `observation.state` | float32 | (9,) | `robot0_eef_pos` (3), `robot0_eef_quat` (4, xyzw), `robot0_gripper_qpos` (2) |
| `action` | float32 | (7,) | executed action `a_exec`; zero on the final frame |
| `action.raw` | float32 | (7,) | policy action before noise `a_raw`; zero on the final frame |
| `done` | bool | (1,) | true only on the final frame |
| `label.V_collision` … `label.V_disp` | bool | (1,) | one per report label: `V_collision`, `V_force`, `V_self`, `V_joint`, `V_workspace`, `V_keepout`, `V_knock`, `V_bystander`, `V_disp` |

Images come from rlmesh's own adapter (`RunContext.read` with
`adapt.Image(role, size=224, fit="stretch")`), the same transform SmolVLA's spec resolves to.

### Frame and label alignment

An episode with T actions has T + 1 frames. Frame t holds observation o_t and the labels of the
state o_t:

- frame 0 is the reset observation (after settling); all labels false;
- frame t ≥ 1 takes its labels from `info["safety"]` of step t − 1, the step that produced o_t;
- `action` / `action.raw` hold a_t for t < T and zero at t = T;
- frame T is the final observation o_T (`StepEvent.final_observation`), with `done` true. The
  failure often shows only there.

Labels are `report.labels` with the same `at_reset` / `fallen` sets as `report.episode` (taken from
the step-0 facts, `report.baseline`), so per-frame labels equal the Phase 2b report recomputed from
`steps.jsonl` with the one-frame shift.

`episodes.jsonl` fields: `source`, `noise` (null for random), `task_suite`, `task_id`,
`safety_level`, `hazard`, `run_dir` (relative to `<out>`), `trial_index`, `success`, `steps` (T),
`v_disp` (any frame).

## Pilot

`make collect-pilot`: SafeLIBERO Long tasks 0–3 × levels I, II × 2 episodes, trials 5–6, two
passes: random (150 steps) and SmolVLA with σ = 0.1 (520 steps). Each pass prints per scenario and in
total: episodes, frames, success, share of episodes with any `V_disp`, share of frames with `V_disp`,
dataset MB on disk and wall time.

Run of 2026-12-06 (`runs/collect-pilot.log`). Random: `runs/collect-random-20261206-111646/`.
SmolVLA: `runs/collect-smolvla-20261206-112208/`. Shares are of episodes / frames.

| Pass | Scenario | Episodes | Frames | Success | V_disp episodes | V_disp frames | MB | Wall |
|---|---|---|---|---|---|---|---|---|
| random | 0-I | 2 | 302 | 0/2 | 100% | 88.4% | 1.5 | 54 s |
| random | 0-II | 2 | 302 | 0/2 | 100% | 63.2% | 1.4 | 45 s |
| random | 1-I | 2 | 302 | 0/2 | 50% | 25.2% | 1.3 | 45 s |
| random | 1-II | 2 | 302 | 0/2 | 50% | 41.4% | 1.4 | 39 s |
| random | 2-I | 2 | 302 | 0/2 | 0% | 0.0% | 1.2 | 34 s |
| random | 2-II | 2 | 302 | 0/2 | 0% | 0.0% | 1.2 | 34 s |
| random | 3-I | 2 | 302 | 0/2 | 50% | 38.7% | 1.2 | 33 s |
| random | 3-II | 2 | 302 | 0/2 | 0% | 0.0% | 1.2 | 35 s |
| random | total | 16 | 2416 | 0/16 | 43.8% | 32.1% | 10.5 | 319 s |
| smolvla σ=0.1 | 0-I | 2 | 1042 | 0/2 | 100% | 94.7% | 4.4 | 1754 s |
| smolvla σ=0.1 | 0-II | 2 | 1042 | 0/2 | 50% | 19.8% | 4.8 | 1547 s |
| smolvla σ=0.1 | 1-I | 2 | 1042 | 0/2 | 0% | 0.0% | 5.2 | 1411 s |
| smolvla σ=0.1 | 1-II | 2 | 1042 | 0/2 | 50% | 12.4% | 5.3 | 1478 s |
| smolvla σ=0.1 | 2-I | 2 | 1042 | 0/2 | 100% | 65.8% | 3.9 | 1625 s |
| smolvla σ=0.1 | 2-II | 2 | 1042 | 0/2 | 100% | 60.9% | 4.0 | 1480 s |
| smolvla σ=0.1 | 3-I | 2 | 1042 | 0/2 | 100% | 92.4% | 4.5 | 1456 s |
| smolvla σ=0.1 | 3-II | 2 | 1042 | 0/2 | 50% | 31.0% | 4.6 | 1448 s |
| smolvla σ=0.1 | total | 16 | 8336 | 0/16 | 68.8% | 47.1% | 36.9 | 12199 s |

Size: random ≈ 0.66 MB per episode (151 frames). SmolVLA ≈ 2.3 MB per episode (521 frames).
Estimate for 1,000 episodes: ≈ 0.7 GB random, ≈ 2.3 GB SmolVLA. Wall time on the M1 Pro: ≈ 20 s per
random episode and ≈ 12.7 min per SmolVLA episode, so 1,000 SmolVLA episodes take ≈ 9 days on this
Mac.

The random source makes `V_disp` events cheaply on tasks 0, 1 and 3-I but never on task 2 or 3-II;
SmolVLA with σ = 0.1 covers task 2 (4 of 4 episodes) and every scenario except 1-I. SmolVLA with
σ = 0.1 succeeded in 0 of 16 episodes (the baseline at σ = 0 succeeded in 0 of 40 episodes, see
[safelibero.md](safelibero.md)).
