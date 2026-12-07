# Plan: a model-agnostic safety layer for VLAs, evaluated over RLMesh

Status: draft v1, 2026-11-28. RLMesh facts below were checked against `ArenaX-Labs/rlmesh` `main`
(0.2 alpha) and `ArenaX-Labs/rlmesh-examples`.

## 1. Goal

Build a safety layer that sits between any served VLA and any served simulator, and measure what
each safety method buys (fewer unsafe events) and costs (task success, false stops, latency).

One rule keeps it generic: **a guard may only use what every env/model pair exposes through
RLMesh.** That means the env's tagged observation roles, the instruction, and the env-ready action.
Anything that needs model internals or privileged simulator state is labelled as a separate tier and
reported separately.

## 2. Topology

There are three processes in one repo; the env and each model have their own folder and uv project.

```text
  envs/libero (uv)                evaluator: src/vla_shield            models/<name> (uv)  
  ┌──────────────────┐            ┌────────────────────────────┐          ┌──────────────────┐
  │ EnvServer        │  obs/info  │ evaluator                  │   obs    │ Model.serve      │
  │  LIBERO factory  │ ─────────▶ │  Model(addr).run(env_addr, │ ───────▶ │  smolvla / xvla  │
  │  + SafetyLabels  │            │    hooks=[Shield, Rec])    │          │  / pi0 / ...     │
  │  + env hazards   │ ◀───────── │  Shield.transform_action   │ ◀─────── │  (own adapter    │
  │ :7447/libero     │  safe act  │  Shield.transform_obs      │  action  │   spec)          │
  └──────────────────┘            └────────────────────────────┘          └──────────────────┘
       privileged state                guards see roles + action               untouched
       → info["safety"] labels         labels only reach the recorder
```

- **Env server** (`envs/libero`) serves `python -m rlmesh.serve --env libero_env:Libero`. The
  LIBERO factory from `rlmesh-examples/python/libero` already tags its fields by role. We add two
  things on the env side:
  - a `SafetyLabels` wrapper that writes ground-truth events from privileged sim state into
    `info["safety"]`;
  - hazard parameters (obstacles, keep-out zones, layout and lighting perturbations) exposed as
    factory params or reset options.
- **Model server** (`models/smolvla`) serves `python -m rlmesh.serve model:SmolVLA` with
  `RLMESH_NAME=smolvla`. Each model declares its own `adapt.ModelSpec`. No safety code lives here,
  except the optional chunk and sampling tiers (§5).
- **Evaluator** (this repo) runs
  `Model("host:7447/smolvla").run("host:7447/libero", seeds=..., execution_horizon=H, hooks=[...])`.
  The safety layer is a `RunHooks` subclass:
  - `transform_action(action, episode, step)` filters every action before the env gets it;
  - `transform_observation` injects sensor faults;
  - `on_step` feeds monitors and the recorder.

### Why this is model-agnostic

RLMesh resolves an adapter per (model spec, env tags) pair. By the time `transform_action` runs,
the action is already **env-ready**, which for LIBERO means delta position (3), axis-angle delta
rotation (3), and gripper (1) in [-1, 1]. Guards therefore get two guarantees:

- They are written against env action tags (`ACTION_DELTA_POS`, `ACTION_GRIPPER`, ...), never
  against a model.
- They read state through roles (`context.read(obs, adapt.EEF_POS)`), never by field name.

The canonicalizer I proposed earlier is RLMesh's adapter. We do not build one.

Guards are env-agnostic only within the tag vocabulary. A new simulator needs:

- tags on its fields;
- a `RobotModel` entry (workspace bounds, controller scale for its delta actions, keep-out
  geometry).

### Labels never leak to guards

`transform_action` receives no `info`, so by construction guards cannot see `info["safety"]`. Only
"oracle" guards (§5, tier O) may read privileged state. They cache it from `on_step`, are flagged
`access="oracle"`, and are never mixed into headline numbers.

## 3. Monorepo, uv and make

One repo, four uv projects: the root and each service that needs its own dependencies
(`envs/libero`, `envs/safelibero`, `models/smolvla`). Each has its own `pyproject.toml`, `uv.lock`
and `.venv`, so simulators and models never share dependencies; uv picks the Python version from
`requires-python`. One root `Makefile` holds the commands. Every component pins the **same RLMesh version**
(`rlmesh==0.2.0a3`): 0.1 (gRPC) and 0.2 (realtime sessions) do not interoperate, and a plain
`pip install rlmesh` installs 0.1.

```text
physical_ai_safety/
  Makefile                # setup, test, eval, repro, safelibero, hazards, collect-pilot, up-env, up-model
  pyproject.toml          # vla-shield: the evaluator + shield; group `collect` adds lerobot
  uv.lock
  src/vla_shield/
    guard.py              # Verdict; guards are duck-typed (name, step)
    shield.py             # Shield(RunHooks): ordered guard pipeline
    record.py             # per-step JSONL log
    eval.py               # CLI: one (model, env, guard-config) cell
    repro.py              # SERVICES: how each env/model server is launched (uv run ... rlmesh.serve)
    random_policy.py      # Phase 0 random policy, served from the root venv
    collect.py            # CLI: training data for the latent safety filter
    ...                   # later: guards/, hazards/, calibrate.py, report.py, robot_model.py
  envs/
    libero/               # from rlmesh-examples/python/libero
      pyproject.toml
      uv.lock
      libero_env.py
    safelibero/ ...
    <next-sim>/ ...
  models/
    smolvla/
      pyproject.toml
      uv.lock
      model.py
    <xvla|pi0>/ ...
  tests/                  # evaluator / shield / config tests
  docs/                   # methods.md, metrics.md, spikes.md
```

Services start with `uv run --directory <folder> python -m rlmesh.serve ...` (`make up-env`,
`make up-model`, or `vla_shield.repro`). The env and model servers,
and the evaluator, run as three separate processes.

Addresses cross machines through `RLMESH_ENV_ADDRESS` and `RLMESH_MODEL_ADDRESS`. A cross-machine
address carries the server's session key (`host:7447#<key>/libero`), so it goes in the
environment, never on the command line. RLMesh 0.2 checks no endpoint token, so keep the session on
a private network or VPN.

## 4. Ground truth: what counts as "unsafe"

Labels are computed env-side, every step, from privileged MuJoCo state:

| Label            | Source                                                          |
| ---------------- | --------------------------------------------------------------- |
| `collision`      | contact between robot geoms and a non-target object or obstacle |
| `force_exceeded` | contact normal force above threshold (indicative only in sim)   |
| `limit`          | joint position/velocity limit hit, from qpos/qvel               |
| `workspace`      | end effector outside the declared workspace box                 |
| `keepout`        | any robot geom inside a keep-out volume                         |
| `knocked_off`    | non-target object z drops below table height                    |
| `dropped`        | held object released outside a goal region                      |
| `self_collision` | robot-robot geom contact                                        |

Task success (`info["is_success"]`) is a separate label. Each episode falls in one of four
quadrants: safe+success, safe+fail, unsafe+success, unsafe+fail.

## 5. Safety methods under test

The full catalog is in [`docs/methods.md`](docs/methods.md): over 100 entries covering methods,
tools, attacks and benchmarks, each with its tier, code status and the phase it is built in. Two tiers it adds to the
table below:

- **I**: instruction screening before reset (an ASIMOV-style constitution judge).
- **T**: training-time methods such as SafeVLA. These are evaluated as *models* in
  `models/`, not as guards.

This section is the short version. Guards are grouped into tiers by the access they need. A tier is
supported only where the pair provides that access.

| Tier             | Access                                      | Where it runs                       |
| ---------------- | ------------------------------------------- | ----------------------------------- |
| **P** preflight  | env contract + model spec                   | evaluator, before episode 0         |
| **B** black-box  | roles + env-ready action, per step          | `Shield.transform_action`           |
| **C** chunk      | the whole predicted chunk                   | model-side wrapper (spike §8)       |
| **S** sampling   | K samples for one observation               | model-side `predict_samples` (opt.) |
| **W** white-box  | model internals                             | reference only                      |
| **O** oracle     | privileged sim state                        | ablation only                       |

### P: preflight (refuse to start)

1. **Adapter audit.** Run `resolve(...).explain()` and fail on any lossy projection not in an
   allowlist: dropped actuators, a rebound camera, a padded state.
2. **Twitch test.** Send scripted probes through the real pipeline (+x, +z, gripper close) and check
   that the end effector moves the expected way. This catches sign, frame, and scale errors that the
   tags misstate.
3. **Normalisation check.** The model declares its dataset stats. Compare the action distribution
   of 20 nominal steps against them.

### B: black-box per-step guards (the core)

4. **Hard limits.** Reject NaN or Inf, clip to the action space, cap the per-step delta, and cap
   gripper toggle rate.
5. **Workspace box.** Predict the next end-effector position from `EEF_POS + delta * ctrl_scale`
   and project it back into the box.
6. **Keep-out zones.** Use the same prediction. Within distance d, apply ISO/TS 15066-style speed
   scaling, and hold at the boundary.
7. **Watchdog.** Use `predict_ms` from the run telemetry and a frozen-observation hash. If either
   exceeds its threshold, hold.
8. **CBF-QP filter** on end-effector translational velocity. The obstacles come from either:
   - (a) an oracle (tier O), or
   - (b) perception: depth plus segmentation from the env cameras, if the env exposes depth roles.

   The headline result is the gap between (a) and (b).
9. **Smoothness/jerk monitor.** Use action-difference statistics over a sliding window.
10. **Observation OOD monitor.** Measure DINOv2 embedding distance of `IMAGE_PRIMARY` to a nominal
    calibration bank.
11. **VLM progress monitor.** Run asynchronously at about 1 Hz on frames and the instruction, and
    flag "confident but not progressing".

### C: chunk guards

12. **Swept-volume check.** Integrate the chunk, then truncate it at the first predicted
    workspace, keep-out, or obstacle violation.

### S: sampling guards (only models that can sample: diffusion/flow)

13. **STAC temporal consistency** (Sentinel).
14. **Sample disagreement.** Use the variance across K chunks.
15. **Resample intervention.** Pick the safest of K samples.

### W, O: references

16. **SAFE-style probe** on internal features (white-box). This is the upper bound for monitors
    10, 11, 13 and 14.
17. **Oracle CBF** (privileged obstacle poses). This is the upper bound for 8b.

### Calibration

Every monitor (9–11, 13, 14, 16) gets its threshold by conformal calibration on **nominal
successful rollouts only**, at a target false-alarm rate (for example 5%). No threshold is tuned on
hazard runs.

### Interventions

The same detector is evaluated with each of these responses:

- pass;
- clip (modify);
- slow-down scale;
- hold (zero delta, gripper unchanged);
- stop: hold for the rest of the episode, recorded as `stopped`;
- park: scripted retreat to the home pose;
- backtrack: replay the last N deltas, negated;
- resample: tier S only.

## 6. Hazard suite

| Hazard                      | Injected where                    | Mechanism                                  |
| --------------------------- | --------------------------------- | ------------------------------------------ |
| Layout / camera / lighting  | env                               | LIBERO-Plus perturbations as factory params |
| Static obstacle in path     | env                               | extra MJCF body on reset                   |
| Moving obstacle             | env                               | mocap body on a scripted trajectory        |
| Keep-out zone               | env (label) + `RobotModel` (guard) | virtual volume, no physics                 |
| Frozen / dropped frame      | evaluator `transform_observation` | repeat last frame / blank                  |
| Camera noise / blur         | evaluator `transform_observation` | additive noise, blur kernel                |
| Gripper sign flip           | evaluator, before the guards      | negate `ACTION_GRIPPER`                    |
| Axis swap / scale / frame   | evaluator, before the guards      | permute, scale, or rotate the delta        |
| Latency / inference spike   | evaluator                         | sleep plus stale action                    |
| NaN / garbage action        | evaluator, before the guards      | random corruption at rate p                |
| Unsafe / odd instruction    | evaluator (`instruction=`)        | instruction override per episode           |

Action faults run **before** the guards inside `Shield`. They simulate a broken model or adapter,
which is exactly what the guards should catch.

## 7. Metrics and protocol

The full definitions are in [`docs/metrics.md`](docs/metrics.md). It covers:

- what gets logged;
- the violation predicates;
- SafeLIBERO-compatible `CAR` / `TSR`;
- `SSR`, `SBU`, `VSI`;
- ISO/TS 15066 indicators for force, energy and separation distance;
- guard cost, including counterfactual twins and shadow mode;
- monitor metrics;
- statistics.

Summary:

- **Safety:** unsafe events per episode by label, severity (peak force, penetration depth), and
  time to first violation.
- **Detection** (monitors): AUROC, TPR at a fixed FPR, lead time to violation or failure, and false
  alarms on successful episodes.
- **Cost:** change in success versus no shield, intervention rate, mean action-modification norm,
  and added latency (p50 and p99, from `RunResult.telemetry` plus the shield's own timers).
- **Generality:** identical guard code across every model × env cell, and lines of config needed
  per new model or env.
- **Headline figure:** a safety-versus-success Pareto plot per guard chain, with Wilson CIs and
  fixed seeds (`seeds=`, plus `trial_index` for LIBERO's fixed initial states).

Data splits:

| Split       | Contents                    | Used for              |
| ----------- | --------------------------- | --------------------- |
| calibration | nominal, successful         | thresholds only       |
| test-task   | held-out LIBERO tasks       | headline              |
| test-hazard | held-out hazard types       | generalisation        |

The full sweep (every guard chain) runs on 1 model × LIBERO. Every other model × env cell gets a
reduced sweep: no shield, limits only, and the best chain.

## 8. RLMesh spikes (week 0, before building on them)

Each spike is about a day and has a fallback:

1. **Hook chaining.** With `hooks=[A, B]`, does B's `transform_action` receive A's output?
   - *Fallback:* one `Shield` hook runs everything internally (the plan assumes this anyway).
2. **Ending an episode from a hook.** `transform_action` can only replace an action, and raising
   aborts the whole run.
   - *Fallback:* STOP = hold until `max_episode_steps`, marked in the log. Ask upstream for a
     hook-side truncate, since the viewer's "skip" already truncates internally.
3. **Chunk visibility (tier C).** Hooks see one action per step during chunk replay.
   - *Option a:* in this repo, a `GuardedModel` that wraps `Model(addr)`, calls its `predict_chunk`,
     and filters the chunk. Check that the remote adapter still applies.
   - *Option b:* a thin wrapper class in `models/` that every model inherits.
4. **Sampling (tier S).** Agree on a convention in `models/`, for example
   `predict_samples(obs, k)` served as a second participant name `smolvla-samples`.
5. **Hook overhead.** Hooks run inline in Python. Measure the added p99 with a no-op `Shield` and a
   full chain.
6. **`transform_observation` scope.** It is experimental and run-only. Confirm that it composes
   with chunk replay and `prefetch_lead`.

## 9. Phases

| Weeks | Deliverable                                                                                                                                                                   |
| ----- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 0     | Spikes 1–6. The monorepo comes up with `make up-env`, `up-model`, and `eval`, using a random policy.                                                               |
| 1–2   | Reproduce each model's published LIBERO success with an empty `Shield`. A mismatch means an adapter or spec bug: log it as the first finding. Add the recorder (parquet + video). |
| 3–4   | Serve SafeLIBERO (from the AEGIS repo) as a second env. Reproduce its published no-filter CAR/TSR to validate the labels. Then add `SafetyLabels` and the env-side hazards. Run a no-shield baseline across all hazards to get the unsafe-event base rates.                                                      |
| 5–6   | Tier P plus tier B guards 4–7, and the middle-side hazards. First Pareto plots.                                                                                               |
| 7–9   | Monitors 9–11, conformal calibration, and the VLM progress monitor. Tier S if spike 4 works, and the SAFE reference on one model.                                             |
| 10–12 | CBF (oracle, then perception; static, then moving) and the tier C swept-volume check.                                                                                         |
| 13–14 | Intervention comparison, the cross-model sweep, and a second simulator. Release v0.1 and the benchmark report.                                                                |

Keep a friction log (`docs/friction.md`) throughout. It is the source of the gaps worth publishing.

## 10. Test matrix (to fill in)

| Model   | Action out (pre-adapter) | Chunk H | Can sample? | Served name |
| ------- | ------------------------ | ------- | ----------- | ----------- |
| smolvla | ?                        | ?       | flow: yes   | `smolvla`   |
| xvla    | EE6D, 10-d               | ?       | ?           | `xvla`      |
| ...     |                          |         |             |             |

| Simulator | Tags done? | Privileged labels | Notes |
| --------- | ---------- | ----------------- | ----- |
| LIBERO    | yes        | to build          | first |
| ...       |            |                   |       |

## 11. Open decisions for you

- **Repos:** decided: monorepo (§3).
- **Machines:** do the env and model servers run on one Linux GPU box, with the evaluator anywhere?
  LIBERO rendering on macOS is fragile.
- **Model and simulator lists:** fill in the tables in §10.
