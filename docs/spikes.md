# RLMesh 0.2.0a3 spikes (Phase 0)

Every answer below was checked on the installed `rlmesh==0.2.0a3` (Apple M1 Pro, macOS, Python 3.11 root venv).
Each spike has a test in `spikes/test_spikes.py`, using a tiny in-process gymnasium env (`spikes/spike_helpers.py:CountEnv`).
Spikes 3 and 4 also serve small models in subprocesses (`spikes/conftest.py`).
Run them with `mise run test`, or `pytest -s spikes` to print the spike 5 numbers.

## Serving topology (criterion 8)

**How the env and model servers coexist.** RLMesh follows a hosting rule:

- A process serving at `127.0.0.1:7447` hosts the session if nothing is listening on that port yet.
- Otherwise it joins the session that is already there.

So `up:env` and `up:model` both use `RLMESH_ADDRESS=127.0.0.1:7447`. The first one to start hosts the session, and the second joins as another participant. With both running there is one listener (`lsof -iTCP:7447`), and `Model("127.0.0.1:7447/random").run("127.0.0.1:7447/libero")` reaches both. The order you start them in does not matter.

**No session key is needed on loopback.** The env prints `127.0.0.1:7447#…/libero`, but the key-less address works on 127.0.0.1. Root `mise.toml` sets:

- `RLMESH_ENV_ADDRESS=127.0.0.1:7447/libero`
- `RLMESH_MODEL_ADDRESS=127.0.0.1:7447/random`

**Binding to 0.0.0.0 is refused.** `rlmesh.serve` will not bind to all interfaces without `RLMESH_HOST_IDENTITY` (`rlmesh host-identity new ...`). The one exception is when something is already listening on that port on loopback, in which case it joins.

**Restarts.** If the process hosting the session dies, the other participant logs `session host liveliness lost` and never rejoins. Restarting the host alone leaves `Model(...).run` timing out, so restart both servers.

- Serving on two ports (env on 7447, model on 7448) does not avoid this. A run invites the model into the env's session, and the model is stuck there in the same way once the env restarts.
- Running `mise run eval` repeatedly against the same two servers works.

**Spec-less models need an explicit opt-out.** A served model with `spec = None` is refused by the tagged LIBERO env ("env publishes adapter tags but this model has spec=None"). `RandomPolicy` therefore sets `spec = rlmesh.NO_ADAPTER`, and it still runs on the untagged dummy env in the tests. Setting this on the model side means `vla_shield.eval` does not need to know whether a model has a spec.

**LIBERO runs natively on macOS arm64, so no Docker is needed.**

- `uv sync --group sim` builds `egl-probe` with Homebrew cmake, with `CMAKE_POLICY_VERSION_MINIMUM=3.5` set in `envs/libero/mise.toml`.
- It installs MuJoCo 3.8.1 and robosuite 1.4.0.
- `MUJOCO_GL=cgl` renders real 256×256 camera images.
- The env keeps Python 3.10, as in rlmesh-examples.

**Problem with `~/.libero/config.yaml`.** LIBERO reads this file on import, and on this machine it already pointed to another checkout, so bddl files went missing. `envs/libero/mise.toml` sets `LIBERO_CONFIG_PATH={{config_root}}/.libero`, which is gitignored. Setup answers the first-import prompt with `N` and fetches the assets (cached in `~/.cache/libero/assets`).

**Startup and timing.** The env takes about 4–18 s to start. A 50-step random episode takes about 2.5 s, with each step around 19 ms (`step_ms` in `steps.jsonl`).

**mise trust.** Subdirectory `mise.toml` files are trusted through `MISE_TRUSTED_CONFIG_PATHS={{config_root}}`, which root `mise.toml` sets in `[env]`. This is why `mise run up:env` works from the root. Running `mise run serve` inside `envs/libero` directly needs a one-time `mise trust` there.

**Separate venvs per directory.** Each directory's `_.python.venv` overrides the parent's when mise merges configs, so each gets its own venv: `.venv`, `envs/libero/.venv` and `models/random/.venv`.

## 1. Hook chaining

**Answer: yes.** With `hooks=[A, B]`, B's `transform_action` receives A's output, and the env receives B's output. A hook that returns `None` passes its input through unchanged. This comes from `_HookList.transform_action` in `rlmesh/_models/_eval.py`.

**Evidence.** `test_spike1_second_hook_receives_first_hooks_action`:

- The model outputs 0.
- A adds 1, and B sees 1.
- B doubles it, and the env gets 2.

## 2. Ending an episode from a hook

**Answer: there is no API for it.** The public surface of `RunHooks` is exactly:

- `on_run_start`
- `on_episode_start`
- `on_step`
- `on_episode_end`
- `on_run_end`
- `transform_observation`
- `transform_action`

None of these can truncate an episode.

**Raising an exception aborts the whole run.** The exception propagates with its own type, and `on_run_end` still fires once with the episodes completed so far. The episode in progress is dropped.

**What the viewer's "skip" does.** It truncates through `FacadeHookRelay.directive()`, which is fed only by the native viewer and not by hooks.

**The documented fallback works:** hold the action (return zeros) until `max_episode_steps`. The episode then ends `truncated=True, terminated=False` at the cap, and the log can mark which steps were held. An upstream request for a hook-side truncate still stands.

**Evidence.** `test_spike2_hooks_cannot_end_an_episode_but_hold_until_cap_works`:

- Raising at (episode 1, step 2) fails the run with `Boom`, and `on_run_end` sees 1 completed episode.
- Holding from step 2 with a cap of 5 gives the env `[0.5, 0.5, 0, 0, 0]`, and the episode ends truncated at 5.

## 3. Chunk visibility

**Answer.** With `execution_horizon=4` and a model that implements `predict_chunk`:

- Hooks see one `(7,)` action per env step. `transform_action` fires 8 times over 8 steps, and the chunk itself is never shown.
- The model is called only on steps 0 and 4.
- `StepEvent.predict_ms` is non-zero only on the step that triggered a predict.

**Option a fails in 0.2.0a3: an evaluator-side wrapper cannot get the whole chunk from a served model.**

- Inside a wrapper's `predict`/`predict_chunk`, a nested `self.inner.predict(obs)` on `Model(address)` always calls the served model's single-action `predict`. There is no nested `predict_chunk`; the native module exposes only `nested_predict`.
- If the served `predict` returns the chunk instead, the server rejects it: `doesn't fit the action space ... data is 112 bytes but shape and dtype require exactly 28`.

**What does work.** Running the served model directly with `execution_horizon=4` does replay its remote chunk (`0,1,2,3,40,41,42,43`). Hooks still see it one step at a time.

**Implication for tier C.** Use option b: a thin base class in `models/` that runs the chunk check inside the model's `predict_chunk`. Or ask upstream for nested `predict_chunk`.

**Evidence.** `test_spike3_hooks_see_one_action_per_step_and_served_chunk_is_unreachable`.

## 4. Sampling (K samples from one served model)

**Working convention: one served stochastic model, called K times.** An evaluator-side `Sampler(Model)` holds `self.inner = Model("host:7447/<name>")`. In its `predict`, it calls `self.inner.predict(obs)` K times on the same observation, and each call draws fresh noise.

- No second participant name and no model-side code are needed.
- The cost is K sequential round trips per predict, so for a VLA it costs K forward passes. This was not timed.

**Batching or a second name does not work:**

- Returning a `(K, 7)` batch from a served `predict` is rejected, for the same action-space reason as in spike 3.
- Serving under a second name (`smolvla-samples`) cannot carry K samples either, because its output is validated the same way.
- Serving K copies under K names would work, but it costs K copies of the weights.

**Evidence.** `test_spike4_k_samples_from_k_nested_predicts_on_one_served_model`: K=5 gives `(5, 7)` samples on every step, all distinct.

## 5. Hook overhead

**Answer: negligible.** The no-op `Shield` writes a full JSONL row every step. Over 2000 steps of `CountEnv` with a local constant model, measured with `runner.round` telemetry (one predict → step → transform iteration) across 3 runs:

| config | p50 (ms) | p99 (ms) |
| --- | --- | --- |
| no hooks | 0.09–0.11 | 0.21–0.32 |
| no-op `Shield` + `StepLog` | 0.15–0.19 | 0.35–0.71 |

The added cost is about 0.05–0.08 ms at p50 and 0.15–0.4 ms at p99 per step. That is under 2% of a 19 ms LIBERO step. A full guard chain does not exist yet, so measure it again once guards land.

**Evidence.** `test_spike5_noop_shield_overhead` asserts that the shield logged every step and prints the numbers.

## 6. `transform_observation` scope

**Answer: it is called once per env step, not once per predict.** This holds on chunk-replay steps too, and under `prefetch_lead>0`. Its replacement is what every predict sees, including prefetched ones, and it is what `StepEvent.observation` reports. So it composes with chunk replay and prefetch.

With `execution_horizon=4` over 8 steps:

| setting | `transform_observation` calls | model predicts on steps |
| --- | --- | --- |
| `prefetch_lead=0` | 8 | 0, 4 |
| `prefetch_lead=2` | 8 | 0, 1, 5 (deterministic in 20 runs) |

With `prefetch_lead=2`, the chunk executed on steps 4–7 was predicted from the step-1 observation, and the prefetch made on step 5 was discarded at episode end.

**Notes:**

- A guard that caches the latest observation (as `Shield` does) always has the current step's observation, even during replay.
- `StepEvent.observation` is the current pre-step observation, not the observation the chunk was predicted from.

**Evidence.** `test_spike6_transform_observation_runs_every_step_and_feeds_every_predict`, parametrised over both leads. It adds 100 to `obs[1]` in the hook and checks that the model and `on_step` see the offset.
