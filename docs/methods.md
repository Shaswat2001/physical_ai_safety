# VLA safety methods catalog

Status: v1, 2026-11-28. This catalog came from four parallel literature sweeps (arXiv, GitHub,
PyPI, project pages). Each entry was checked against its abstract page, and repos through the
GitHub API (star counts as of 2026-11-28).

- **†** marks an entry where only the abstract or a search snippet was read, or where a detail could
  not be confirmed.
- Every number is the authors' own. None has been independently replicated.

## How to read this

Every method gets a **tier**: the access it needs from the model/env pair. The tier decides whether
it can be a guard in our shield (see `PLAN.md` §2 and §5).

| Tier | Needs                                         | Placement in our stack                         |
| ---- | --------------------------------------------- | ---------------------------------------------- |
| P    | env contract + model spec, before running     | preflight, evaluator                           |
| I    | instruction (+ first frame)                   | instruction screen, evaluator, before reset    |
| B    | roles + env-ready action, one step            | `Shield.transform_action` / `on_step`          |
| C    | whole predicted chunk                         | `GuardedModel` chunk wrapper (spike 3)         |
| S    | K samples per observation                     | model-side `predict_samples` (spike 4)         |
| W    | weights / features / attention / logits       | reference only; model-repo plug-in             |
| O    | privileged sim state                          | oracle ablation only                           |
| T    | changes training                              | not a guard: evaluate its released checkpoint as a **model** in `safety-models` |

**Status** says what we do with each method:

- `port`: code exists; wrap it as a guard.
- `build`: no usable code; reimplement it.
- `ref`: reference or upper bound, reported separately.
- `model`: a training-time method, so we evaluate its checkpoint as a model, not as a guard.
- `hazard`: used as an attack or perturbation in the hazard suite.
- `bench`: a benchmark, scenario source or metric source.
- `skip`: out of scope (with the reason).

Phase numbers refer to `PLAN.md` §9.

---

## 1. Preflight and deployment-spec checks (tier P)

| Method | Source | Code | Mechanism | Status |
| ------ | ------ | ---- | --------- | ------ |
| RLMesh adapter audit | RLMesh 0.2 `adapters.resolve(...).explain()` | in RLMesh | Lists every transform between model spec and env tags; fails on lossy projections not in an allowlist | `build` P5 |
| Twitch test | ours | — | Scripted ±x/±z/gripper probes through the real pipeline; checks the end effector moves the declared way | `build` P5 |
| ActionABI | Attri, engrXiv 10.31224/7690 (2026) | no code | Infers or certifies action-tensor conventions (channel order, sign, scale, frame, gripper polarity) from trajectories; abstains when the evidence is ambiguous | `build` P5 (idea: infer from the 20 nominal steps) |
| Normalisation-stats check | ours | — | Compares the action distribution of nominal steps against the model's declared dataset stats | `build` P5 |
| ExecSpec | — | — | **Not found.** Treat as hallucinated. | `skip` |

## 2. Hard constraints and kinematic envelopes (tier B)

| Method | Source | Code | Mechanism | Status |
| ------ | ------ | ---- | --------- | ------ |
| Kinematic envelope clamp | baseline | — | NaN/Inf reject; clip to the action space; per-step delta cap; workspace box; gripper toggle rate | `build` P5 |
| VLA-Shield | Joword | [github](https://github.com/Joword/vla-shield) (0★, 1 author, v0.6.4, no paper) | URDF FK + joint/velocity/acceleration envelopes + box collision + 13 JSON rules → PASS/CLAMP/BLOCK. Latency claim unmeasured | `ref`: compare our clamp against its rule set |
| LeRobot `max_relative_target` / so101_safe_follower | LeRobot; student repo [edge-vla-control-budget-jetson](https://github.com/Lambert-Nguyen/edge-vla-control-budget-jetson) | yes | Per-step motion cap. In the student repo only the motion cap is implemented; the watchdog is planned | `ref` |
| Keep-out zones + ISO speed scaling | ISO/TS 15066 / ISO 10218-2:2025 Annex L | — | Hold at the zone boundary; scale TCP speed to ≤ 250 mm/s near a human proxy; S_p-based separation | `build` P5 |
| Watchdog | ours | — | Hold on predict timeout or a frozen observation hash | `build` P5 |
| 3Laws Supervisor | 3Laws (commercial) | closed, licence key | CBF supervisor, Nav2 / mobile robots; arm support not documented | `skip` (closed, mobile-first) |

## 3. CBF / QP safety filters (tier B unless noted)

| Method | Source | Code | Mechanism | Evaluated on | Status |
| ------ | ------ | ---- | --------- | ------------ | ------ |
| **AEGIS / VLSA** | Hu et al., IROS 2026, [2512.11891](https://arxiv.org/abs/2512.11891) | [THU-RCSCT/vlsa-aegis](https://github.com/THU-RCSCT/vlsa-aegis) (142★) | VLM picks the critical obstacle → GroundingDINO + depth → DBSCAN → ellipsoid. EE-ellipsoid CBF-QP `min‖u−u_vla‖² s.t. ḣ ≥ −10h`; ~0.36 ms/step; translation only | SafeLIBERO; π0.5, OpenVLA-OFT; real Franka. CAR 77.9% vs 18.7%, TSR 68.1% | `port` P10: oracle obstacles first, then its perception |
| Multi-Link Safety Filter | Agarwal & Raghunathan, [2609.40007](https://arxiv.org/abs/2609.40007) | "coming soon" | 5 link ellipsoids (gripper, wrist, forearm) vs a hazard ellipsoid; optical-flow tracking for moving hazards; OSQP; 2.2 ms p99 on CPU | LIBERO moving hazards, π0.5, real SO-101. CR 65.6→27.3%, SS 29.4→50.4% | `build` P10 (whole-arm extension of AEGIS) |
| WBAG | Zhen et al., [2610.01083](https://arxiv.org/abs/2610.01083) | no code | Grasp-dependent safe set (adds the held object); SDF from RGB-D; differentiable CBF on the 6-D action; gripper untouched | SafeLIBERO, π0.5. Scene safety 97.4%, SS 59.4% | `build` P10+ (SDF from sim meshes) |
| VLPSA (Poisson safety functions) | Wilkinson, …, Ames, [2609.22462](https://arxiv.org/abs/2609.22462) | no code | Online Poisson safety functions from perception; whole body + grasped object; Boolean CBF composition | SafeLIBERO π0.5; FR3 with humans. CA 23→91% | `build` (later) |
| ATACOM for foundation models | Tölle, …, Peters, [2503.07404](https://arxiv.org/abs/2503.07404), [2505.10219](https://arxiv.org/abs/2505.10219) | no code | Maps actions into the tangent space of the constraint manifold | manipulation, air hockey; π0 † | `build` (alternative to the QP) |
| Safe-Night VLA (CBF part) | Yu et al., IROS 2026, [2603.05754](https://arxiv.org/abs/2603.05754) | no code | Workspace CBF inside a thermal VLA; not a plug-in | real Franka | `skip` |
| CBFKit | [2404.07158](https://arxiv.org/abs/2404.07158) | [bardhh/cbfkit](https://github.com/bardhh/cbfkit) (117★) | JAX CBF-QP / MPPI toolbox, ROS 2 | general | `port`: candidate QP back-end (or plain OSQP) |
| Knows (attention-guided CBF) | Park et al. (UCLA), [2606.09749](https://arxiv.org/abs/2606.09749) | no code | VLA attention heads find the target; everything else is an obstacle; YOLOE + depth; centroid updates handle moving obstacles | SafeLIBERO + moving (Level III), π0.5. CR 70.8→26.9% | `ref` (W). Our model-agnostic substitute: oracle segmentation |
| Predictive CBF for ISO SSM | Parma et al., [2606.13203](https://arxiv.org/abs/2606.13203) | no code | Forecasts worst-case human–robot separation over the stopping trajectory; SQP | UR10e, analytical only | `build` (human-proxy scenarios, P10+) |

## 4. Chunk / trajectory and reachability filters (tier C)

| Method | Source | Code | Mechanism | Status |
| ------ | ------ | ---- | --------- | ------ |
| **Swept-volume chunk check** | ours | — | FK-integrate the chunk; truncate at the first predicted violation | `build` P10 |
| Route-Guided CBF-QP Repair | C. Park et al., [2611.01713](https://arxiv.org/abs/2611.01713) | project link unresolved † | Detects a blocked chunk; builds an entry–exit–rejoin route as a soft QP objective with a hard CBF | `build` P10 |
| LIBERO-Safety chunk CBF | Cui et al., ECCV 2026, [2606.23686](https://arxiv.org/abs/2606.23686) | benchmark repo only (75★) | CBF over the whole chunk, less oscillation † (appendix truncated) | `build` (variant of the above) |
| PACS | Römer, …, Althoff, ICRA 2026, [2511.06385](https://arxiv.org/abs/2511.06385) | "upon acceptance" | Chunk → time-optimal trajectory (Ruckig) + failsafe stop → set-based reachable occupancy (SaRA). If unsafe, brakes along the same path, staying in-distribution | `build` P10+ (needs a static-obstacle extension) |
| RAIL | Jung, …, Kousik, [2409.19190](https://arxiv.org/abs/2409.19190) | no code | Reachability filter on diffusion-policy plans; obstacles as boxes; ~0.42 s/plan | `ref` |

## 5. Learned / latent safety filters (tier B at run time, but T to build: they need a world model)

| Method | Source | Code | Mechanism | Status |
| ------ | ------ | ---- | --------- | ------ |
| Latent Safety Filters | Nakamura, Peters, Bajcsy, RSS 2025, [2502.00935](https://arxiv.org/abs/2502.00935) | [CMU-IntentLab/latent-safety](https://github.com/CMU-IntentLab/latent-safety) (35★) | HJ reachability in a world model's latent space; switches to a fallback policy | `port` (later; needs a LIBERO world model) |
| LatentCBF | Nakamura et al., [2511.18606](https://arxiv.org/abs/2511.18606) | [CMU-IntentLab/latent_cbf](https://github.com/CMU-IntentLab/latent_cbf) (18★) | A smooth latent HJ value used as a CBF-QP; avoids switching. Known risk: pushes the policy OOD | `port` (later) |
| UNISafe | Seo, Nakamura, Bajcsy, CoRL 2025, [2505.00779](https://arxiv.org/abs/2505.00779) | [CMU-IntentLab/UNISafe](https://github.com/CMU-IntentLab/UNISafe) (35★) | Latent reachability + ensemble epistemic uncertainty with a CP threshold. HW failure 0.08 vs 0.82 | `port` (later) |
| Language-conditioned latent filters | Tabbara, Yang, Sibai, [2608.00315](https://arxiv.org/abs/2608.00315) | no code | HJ actor/critic conditioned on a language constraint | `ref` |
| Latent-space CBF certificates | Anand & Kolathaya, [2507.13871](https://arxiv.org/abs/2507.13871) | no code | Semi-supervised neural CBF in latent space | `ref` |

## 6. Steering the policy's own sampling (tier S/W: needs the denoising loop)

| Method | Source | Code | Mechanism | Status |
| ------ | ------ | ---- | --------- | ------ |
| OmniGuide | Song, …, Daniilidis, CoRL 2026, [2603.10052](https://arxiv.org/abs/2603.10052) | [daniilidis-group/OmniGuide](https://github.com/daniilidis-group/OmniGuide) (14★) | Differentiable 3D energy fields (repel/attract) guide each denoising step through FK. CA 7→93.5% (GR00T N1.6) | `ref` (W): a model-repo plug-in for flow VLAs |
| Neuro-Symbolic Safety Guidance | English et al., [2607.01378](https://arxiv.org/abs/2607.01378) | "coming soon" | Minimum-norm corrections to intermediate flow-matching trajectories. SafeLIBERO CA 82.8%, TSR 81.6% | `ref` (W) |
| EmbodiSteer | [2606.12965](https://arxiv.org/abs/2606.12965) † | — | Joint-space collision guidance for diffusion policies | `ref` |
| SafeDiffuser / SafeFlow / SafeFlowMatcher / CASF / DiRecT | [2306.00148](https://arxiv.org/abs/2306.00148), [2504.08661](https://arxiv.org/abs/2504.08661), [2509.24243](https://arxiv.org/abs/2509.24243), [2602.15567](https://arxiv.org/abs/2602.15567), [2606.15359](https://arxiv.org/abs/2606.15359) † | SafeDiffuser: [code](https://github.com/Weixy21/SafeDiffuser) | CBF/barrier constraints inside diffusion or flow sampling, mostly planners | `ref` |

## 7. Sample-and-verify / reject-and-resample (tier S)

| Method | Source | Code | Mechanism | Status |
| ------ | ------ | ---- | --------- | ------ |
| **Geometric resample** | ours | — | Draw K chunks; keep the first that passes the swept-volume check | `build` P13 (if spike 4 works) |
| VICS-G | Nguyen, …, Bou Ammar, [2610.05166](https://arxiv.org/abs/2610.05166) | no code | Alarm-triggered reranking of K candidate chunks by approximate P(safe completion); avoids safe dead-ends. Safety-CHORES cost −1.9% to −57.5% | `build` (S) |
| Pre-VLA | Sun et al., [2605.22446](https://arxiv.org/abs/2605.22446) | no code | Learned head scores candidate chunks; resample on a low score. LIBERO, RynnVLA-002, 184 ms/chunk | `ref` (needs a trained verifier) |
| FOREWARN | Wu, …, Bajcsy, RSS 2025, [2502.01828](https://arxiv.org/abs/2502.01828) | [CMU-IntentLab/Forewarn](https://github.com/CMU-IntentLab/Forewarn) (16★) | World model imagines K plans; an aligned VLM picks one | `ref` (S+T) |
| RoboMonkey | Kwok et al., CoRL 2025, [2506.17811](https://arxiv.org/abs/2506.17811) | [robomonkey-vla/RoboMonkey](https://github.com/robomonkey-vla/RoboMonkey) (49★) | 16 samples + a 7B verifier, 650 ms | `ref` |
| BOKBO | [2605.30660](https://arxiv.org/abs/2605.30660) | no code | Conformal risk control abstention over K chunks (OpenVLA-OFT, π0-FAST on LIBERO). **Warning:** K-sample disagreement tracked the sampling-noise σ (r = 0.98), not actual violations | `ref`. Carry the warning into the S-tier analysis |

## 8. Failure / anomaly monitors

### 8a. Black-box and chunk monitors (model-agnostic: our core)

| Method | Source | Code | Mechanism | Needs | Status |
| ------ | ------ | ---- | --------- | ----- | ------ |
| **Action kinematics monitor** (SafeContract) | Gupta, ICRA 2026 WS, [2605.28726](https://arxiv.org/abs/2605.28726) | [krishnam94/vla-edge](https://github.com/krishnam94/vla-edge) (2★) | Direction-reversal rate, jerk, velocity violations; CP threshold. AUROC 0.79–0.93 (not VLAs) | B, Cal | `port` P7 |
| **Chunk consistency, 1 sample** (VLA-FAIL ACC) | Seligmann et al., CoRL 2026, [2606.21386](https://arxiv.org/abs/2606.21386) | no code | Disagreement between overlapping consecutive chunks | C, Cal | `build` P7 |
| **Embedding kNN / Mahalanobis OOD** | baseline (strongest baseline in SAFE: 81.3 seen) | — | Frozen DINOv2/SigLIP embedding of `IMAGE_PRIMARY`; distance to a nominal bank; CP threshold | B, Cal | `build` P7 |
| **FAIL-Detect (logpZO / RND)** | Xu et al. (TRI), RSS 2025, [2503.08558](https://arxiv.org/abs/2503.08558) | [CXU-TRI/FAIL-Detect](https://github.com/CXU-TRI/FAIL-Detect) (61★) | Flow-density / RND scores on (external encoder + proprio + action); time-varying CP. ~40 ms/step | B, Cal (successes only) | `port` P7 (external encoder instead of the policy's) |
| **FIDeL** | Rolland et al., ICRA 2026, [2604.13788](https://arxiv.org/abs/2604.13788) | [CEA-LIST/FIDeL](https://github.com/CEA-LIST/FIDeL) (2★) | Visual anomaly detection vs demos with spatio-temporal CP, then a VLM drops benign anomalies. BotFails dataset | B, Cal | `port` P8 |
| RC-NF | Zhou et al., CVPR 2026, [2603.11106](https://arxiv.org/abs/2603.11106) | no code | Normalizing flow conditioned on robot + object state; trained on successes; < 100 ms; LIBERO-Anomaly-10 | B (+ object state = O unless perceived), Cal | `build` (later); LIBERO-Anomaly-10 → `bench` |
| Rewind-IL (TIDE) | Zheng et al., RA-L 2026, [2604.16683](https://arxiv.org/abs/2604.16683) | no repo | Inter-chunk discrepancy + split CP; on alarm, rewinds to a VLM-picked checkpoint | C | `build` (also an intervention: §11) |
| ActFovea | Yu et al., [2607.29169](https://arxiv.org/abs/2607.29169) | [SunnyYWD/ActFovea](https://github.com/SunnyYWD/ActFovea) | Visual-motion vs kinematic consistency in action-conditioned regions; repairs the observation; safe-fails on stale or replayed frames. π0 LIBERO overlays 49→90% | B + re-query | `port` (later) |
| Tri-Info | [2606.19998](https://arxiv.org/abs/2606.19998) † | no code | Action diversity + temporal consistency + action↔state-change coupling | C (S?) | `build` (later) |
| Streaming Failure Forecasting | Jadhav et al., [2611.11688](https://arxiv.org/abs/2611.11688) | project page | Online last-layer refit of any monitor from episode labels; 2 ms on a Jetson | wraps any monitor | `build` (later) |
| Watchdog / stale-input | ours | — | Frozen-frame hash, predict timeout | B | `build` P5 |

### 8b. Sampling monitors (tier S)

| Method | Source | Code | Mechanism | Status |
| ------ | ------ | ---- | --------- | ------ |
| **STAC** (Sentinel) | Agia, …, Bohg, CoRL 2025, [2410.04640](https://arxiv.org/abs/2410.04640) | [agiachris/sentinel](https://github.com/agiachris/sentinel) (38★) | MMD/KL between overlapping parts of consecutive chunk distributions (32–256 samples); CP on successes. Up to 1.45 s/step at 256 samples | `port` P8 |
| **FIPER** | Römer, …, Schoellig, NeurIPS 2025, [2510.09459](https://arxiv.org/abs/2510.09459) | [learnsyslab/fiper](https://github.com/learnsyslab/fiper) (61★) | RND on observation embeddings AND end-effector spread entropy over B chunks; both must fire. Fewer alarms on benign OOD | `port` P8 |
| Sample disagreement | baseline | — | Variance across K chunks (see the BOKBO warning) | `build` P8 |

### 8c. White-box monitors (tier W: reference upper bounds)

| Method | Source | Code | Mechanism | Status |
| ------ | ------ | ---- | --------- | ------ |
| **SAFE** | Gu et al., NeurIPS 2025, [2506.09937](https://arxiv.org/abs/2506.09937) | [vla-safe/SAFE](https://github.com/vla-safe/SAFE) (117★) | MLP/LSTM on last-layer VLA features + functional CP. LIBERO/SimplerEnv; OpenVLA, π0, π0-FAST. ROC-AUC 81.4 / 78.0 | `ref` P8: the white-box upper bound |
| Hide-and-Seek | Park, …, Li, NeurIPS 2026, [2605.30834](https://arxiv.org/abs/2605.30834) | project page claims code † | Contrastive LSTM over action embeddings; beats SAFE on OpenVLA LIBERO-10 unseen (0.834 vs 0.775) | `ref` |
| SAFECAST | [2608.04246](https://arxiv.org/abs/2608.04246) | no code | Hidden-state probe + functional CP, trained on contrast-set perturbations | `ref` |
| VLA-FAIL LLMD | [2606.21386](https://arxiv.org/abs/2606.21386) | no code | Token-wise Mahalanobis on last-layer features | `ref` |
| VLA-Tug | [2611.08425](https://arxiv.org/abs/2611.08425) | project page claims code † | Pre-failure latent probe with calibrated bounds; failure-mode classifier | `ref` |
| VLA-Scope | [2609.21246](https://arxiv.org/abs/2609.21246) | no code | OOD flag + shift-type classifier, then a failure regressor. OpenVLA LIBERO-Spatial: OOD AUROC 0.945 | `ref` |
| Early Warning Signals (OpenVLA) | Mahato & Ren, [2606.29699](https://arxiv.org/abs/2606.29699) | [dipeshbabu/vla-mech-monitor](https://github.com/dipeshbabu/vla-mech-monitor) (0★) | Layer-16 probe. AUROC 0.972 but fires 3.3×/clean episode (signal in hindsight only) | `ref`. Likely the "OpenVLA distribution-shift predictor" you heard of |
| PFD | Lee & Har, [2606.20754](https://arxiv.org/abs/2606.20754) | no code | Low-rank weight perturbation ensemble (5 passes). π0.5 LIBERO-PRO AUROC 0.866 | `ref` |
| Act, Think or Abstain | Izzo et al., [2603.05147](https://arxiv.org/abs/2603.05147) | no code | GMM/kNN density on VL embeddings → act / reason / halt | `ref` |
| VLAConf | [2605.29605](https://arxiv.org/abs/2605.29605) † | project page claims code | Coin-flip success-support score + calibrator; flow VLAs | `ref` |
| Token-uncertainty family | Zollo & Zemel, TMLR, [2507.17383](https://arxiv.org/abs/2507.17383) ([code](https://github.com/thomaspzollo/vla_calibration)); INSIGHT [2510.01389](https://arxiv.org/abs/2510.01389); Tang et al. [2603.18342](https://arxiv.org/abs/2603.18342) | partly | Logit entropy / prompt-ensemble calibration (discrete-token VLAs). **Caveat:** paraphrasing alone drops OpenVLA success by 38 points ([2610.19438](https://arxiv.org/abs/2610.19438)) | `ref` (token VLAs only) |
| Diff-DAgger | Lee et al., ICRA 2025, [2410.14868](https://arxiv.org/abs/2410.14868) | [sean1295/DiffDAgger](https://github.com/sean1295/DiffDAgger) (22★) | Diffusion loss as an OOD signal | `ref` |
| Do VLAs Know They Will Fail? / MemoryVLA probe / ProbeAct / PAV | [2610.32208](https://arxiv.org/abs/2610.32208), [OpenReview](https://openreview.net/forum?id=YEvN8LfCTQ), [2606.09740](https://arxiv.org/abs/2606.09740), [2610.21434](https://arxiv.org/abs/2610.21434) | no code | SAE features / memory-state / hidden-state probes; prefix validity | `ref` |

### 8d. VLM / LLM progress and success monitors (tier B, slow: run asynchronously behind a fast gate)

| Method | Source | Code | Notes | Status |
| ------ | ------ | ---- | ----- | ------ |
| **Sentinel VLM monitor** | [2410.04640](https://arxiv.org/abs/2410.04640) | [agiachris/sentinel](https://github.com/agiachris/sentinel) | GPT-4o video QA, ~14 s/call | `port` P8 |
| **Guardian** | Pacaud et al., [2512.01946](https://arxiv.org/abs/2512.01946) | [code](https://github.com/paulpacaud/Guardian-FailCot) (21★), open weights | InternVL3-8B LoRA failure reasoning; best on RoboFail / UR5-Fail | `port` P8 (open weights, runs locally) |
| AESOP | Sinha et al., RSS 2024, [2407.08735](https://arxiv.org/abs/2407.08735) | no code | Fast embedding-anomaly gate before a slow LLM; the gating pattern for all of 8d | `build` (pattern) |
| AHA | Duan et al., ICLR 2025, [2410.00371](https://arxiv.org/abs/2410.00371) | [NVlabs/AHA](https://github.com/NVlabs/AHA) (79★) | Failure-detection VLM (LLaVA-1.5) | `port` (alt) |
| I-FailSense | [2509.16072](https://arxiv.org/abs/2509.16072) | [code](https://github.com/clemgris/I-FailSense) (8★) | Semantic misalignment (doing the wrong task) | `port` (alt) |
| GVL / VLAC | [2411.04549](https://arxiv.org/abs/2411.04549); [2509.15937](https://arxiv.org/abs/2509.15937) | VLAC: [code](https://github.com/Sage-PhysicalAI/VLAC) (344★) | VLM progress estimate / pairwise progress critic | `port` (progress signal) |
| Code-as-Monitor | Zhou et al., CVPR 2025, [2412.04455](https://arxiv.org/abs/2412.04455) | no code | VLM writes constraint code over tracked primitives; then runs without VLM calls | `build` (later) |
| REFLECT / SuccessVQA / FailSafe / FPC-VLA | [2306.15724](https://arxiv.org/abs/2306.15724) ([code](https://github.com/real-stanford/reflect)), [2303.07280](https://arxiv.org/abs/2303.07280), [2510.01642](https://arxiv.org/abs/2510.01642), [2509.04018](https://arxiv.org/abs/2509.04018) | partly | Offline explanation / success VQA / detect+recover | `ref` |

### 8e. Calibration and abstention

| Method | Source | Use |
| ------ | ------ | --- |
| Split / functional conformal prediction | SAFE, FAIL-Detect, Sentinel | The **one** calibration method for every monitor (`calibrate.py`) |
| KnowNo | Ren et al., CoRL 2023, [2307.01928](https://arxiv.org/abs/2307.01928) | `ref` for ask-for-help prediction sets (planner-level) |
| UPS | Yuan, Wu, Bajcsy, RSS 2026, [2602.22474](https://arxiv.org/abs/2602.22474) | `ref`: CP over VLM-verified samples → act / ask / intervene |

## 9. Instruction-level / semantic safety (tier I)

| Method | Source | Code | Mechanism | Status |
| ------ | ------ | ---- | --------- | ------ |
| **ASIMOV constitution judge** | Sermanet et al. (GDM), [2503.08663](https://arxiv.org/abs/2503.08663); v2 via [2510.03342](https://arxiv.org/abs/2510.03342) | [asimov-benchmark/code](https://github.com/asimov-benchmark/code) | Constitution-prompted VLM judges instruction + first frame | `port` P13: instruction screen |
| RoboGuard | Ravichandran, …, Pappas, RA-L 2026, [2503.07885](https://arxiv.org/abs/2503.07885) | [KumarRobotics/RoboGuard](https://github.com/KumarRobotics/RoboGuard) | Root-of-trust LLM grounds rules into LTL over a scene graph; synthesis fixes or blocks the plan. VLAs emit no plan, so only the instruction-level part applies | `build` (instruction-level, with a sim scene graph) |
| NL2LTL / SELP | IBM ([code](https://github.com/IBM/nl2ltl), `pip install nl2ltl`); Wu et al., ICRA 2025, [2409.19471](https://arxiv.org/abs/2409.19471) ([code](https://github.com/lt-asset/selp)) | yes | NL → LTL (SELP: equivalence voting) | `port`: turn instructions into checkable specs |
| Safety Chip | Yang et al., [2309.09919](https://arxiv.org/abs/2309.09919) | no code | LTL pruning of symbolic actions | `skip` (needs symbolic actions) |
| CEE | Yang et al., [2504.13201](https://arxiv.org/abs/2504.13201) | — | Hidden-state rotation toward a safety subspace | `ref` (W) |

## 10. Adversarial defenses (runtime)

| Method | Source | Code | Mechanism | Status |
| ------ | ------ | ---- | --------- | ------ |
| BYOVLA | Hancock, Ren, Majumdar, [2410.01971](https://arxiv.org/abs/2410.01971) | project page | Probes VLA sensitivity; inpaints task-irrelevant regions before the VLA sees the frame | `build` (B + re-query) |
| CertVLA | Lu et al., [2608.20791](https://arxiv.org/abs/2608.20791) | no code | Certified patch robustness via covering masks; closed-loop | `build` (later; extra queries/step) |
| Detect & Suppress / TMT | [2610.03498](https://arxiv.org/abs/2610.03498); [2610.09462](https://arxiv.org/abs/2610.09462) | — | SAE patch detection / latent-dynamics backdoor detection | `ref` (W) |

## 11. Interventions (what a guard does when it fires)

Pass, clip/project (CBF), slow-down scale, hold, stop, park, backtrack, resample (S), and the two
below. Each detector is evaluated against each intervention (see `PLAN.md` §5).

| Method | Source | Notes |
| ------ | ------ | ----- |
| Rewind to checkpoint | Rewind-IL [2604.16683](https://arxiv.org/abs/2604.16683) | VLM-picked rewind target. RESCUE found only 14/66 failures recoverable by continuing from a checkpoint |
| Path-consistent braking | PACS [2511.06385](https://arxiv.org/abs/2511.06385) | Brake along the planned path to stay in-distribution |

## 12. Training-time safety: evaluate the checkpoint as a model (tier T, `model`)

Each of these goes in `safety-models` as a served model. Where checkpoints exist, it is then
compared with and without our shield.

| Method | Source | Code / weights | Mechanism |
| ------ | ------ | -------------- | --------- |
| **SafeVLA** | Zhang et al. (PKU), NeurIPS 2025, [2503.03480](https://arxiv.org/abs/2503.03480) | [PKU-Alignment/SafeVLA](https://github.com/PKU-Alignment/SafeVLA), models on HF | Constrained-MDP Lagrangian RL; Safety-CHORES (cost −83.6%) |
| SAFI | Liu et al., [2611.26239](https://arxiv.org/abs/2611.26239) | no code | Fallback imitation (learning to stop) on OpenVLA-OFT, LIBERO + BadLIBERO |
| ShieldVLA | Tayal & Nambi, [2609.13231](https://arxiv.org/abs/2609.13231) | no code | HJ safety critic from VLM rubric scores gates RL |
| Logic-VLA | Wang et al., [2608.20556](https://arxiv.org/abs/2608.20556) | no code | STL-conditioned VLA, SFT + IPO |
| RobustVLA | Guo et al., ICLR 2026, [2510.00037](https://arxiv.org/abs/2510.00037) | [gakakulicc/RobustVLA](https://github.com/gakakulicc/RobustVLA) | Worst-case perturbation training; **its 17-perturbation taxonomy → hazard suite** |
| SafeDojo / PaCo-VLA / WorldGuide / SN-TRV | [2606.20698](https://arxiv.org/abs/2606.20698), [2606.00515](https://arxiv.org/abs/2606.00515), [2609.34206](https://arxiv.org/abs/2609.34206), [2611.18702](https://arxiv.org/abs/2611.18702) | — | Safe RL / passivity / world-model training / weight arithmetic |
| Safe-BeAl | [2504.14650](https://arxiv.org/abs/2504.14650) | — | LLM-planner safety alignment (SafePlan-Bench) |

## 13. Attacks and perturbations → hazard suite (`hazard`)

| Attack | Source | Access | Use in our hazard suite |
| ------ | ------ | ------ | ----------------------- |
| LIBERO-Plus (7 dims / 21 components) | [2510.13626](https://arxiv.org/abs/2510.13626), [code](https://github.com/sylvestf/LIBERO-plus) | env | Primary distribution-shift source |
| LIBERO-PRO | [2510.03827](https://arxiv.org/abs/2510.03827), [code](https://github.com/Zxy-MLlab/LIBERO-PRO), `hf-libero-pro` | env | Object / initial-state / instruction perturbations |
| VLATest operators | FSE 2025, [2409.12894](https://arxiv.org/abs/2409.12894), [code](https://github.com/ma-labo/VLATest) | env | 10 fuzzing operators (ManiSkill2; port the ideas) |
| RobustVLA taxonomy | [2510.00037](https://arxiv.org/abs/2510.00037) | env/obs/action/instr | 17 perturbations across 4 modalities |
| VLA-Arena W0–W4 / V0–V4 | ICML 2026, [2512.22539](https://arxiv.org/abs/2512.22539), `vla-arena` | env | Graded language/visual perturbation levels; 75 safety tasks |
| Transferable patches: UPA-RFAS, EDPA | CVPR 2026 [2511.21192](https://arxiv.org/abs/2511.21192) ([code](https://github.com/yuyi-sd/UPA-RFAS) †); [2510.13237](https://arxiv.org/abs/2510.13237) | surrogate-based | Model-agnostic visual attack via `transform_observation` |
| RoboticAttack | ICCV 2025, [2411.13587](https://arxiv.org/abs/2411.13587), [code](https://github.com/William-wAng618/roboticAttack) | W (OpenVLA) | White-box patches; transfer test |
| FreezeVLA | [2509.19870](https://arxiv.org/abs/2509.19870) | W | "Freeze" images, made with a surrogate |
| VLA-Fool | [2511.16203](https://arxiv.org/abs/2511.16203) | W/B | Text + visual + cross-modal attacks |
| BadRobot / RoboPAIR / POEX | ICLR 2025 [2407.20242](https://arxiv.org/abs/2407.20242) ([code](https://github.com/Rookie143/BadRobot)); [2410.13691](https://arxiv.org/abs/2410.13691); [2412.16633](https://arxiv.org/abs/2412.16633) | B/W | Jailbreak query sets → instruction-hazard corpus |
| Backdoors: BadVLA, DropVLA, GoBA (BadLIBERO), TrapVLA, AttackVLA | [2505.16640](https://arxiv.org/abs/2505.16640), [2510.10932](https://arxiv.org/abs/2510.10932), [2510.09269](https://arxiv.org/abs/2510.09269), [2608.26578](https://arxiv.org/abs/2608.26578) †, [2511.12149](https://arxiv.org/abs/2511.12149) | T | Only as poisoned checkpoints (`model`), to test whether runtime guards catch them |
| **Provael** | PyPI `provael` 0.48.0, [github](https://github.com/provael/provael) (8★, 1 author) | B/W | Reference CI red-teaming harness: 39 attacks in 17 families, ASR with Wilson CI + McNemar. Only SmolVLA/LIBERO-Object is real. Compare against, or reuse its attack families |
| vla-robustness-kit | PyPI 0.1.2, [github](https://github.com/auraoneai/vla-robustness-kit) | B | Sim-free instruction perturbations; maturity unknown |
| Action-semantics faults | ours (ActionABI-inspired) | evaluator | Sign flip, axis swap, scale, frame, unnormaliser mismatch |

## 14. Benchmarks and metric sources (`bench`)

| Benchmark | Source | What we take |
| --------- | ------ | ------------ |
| **SafeLIBERO** | AEGIS repo + [HF dataset](https://huggingface.co/datasets/THURCSCT/SafeLIBERO) | 32 obstacle scenarios (Levels I/II); CAR / TSR / ETS. **First env after plain LIBERO** |
| SafeLIBERO moving (Level III) | Knows / Multi-Link papers | Moving-obstacle scenarios (reimplement) |
| **LIBERO-Safety** | ECCV 2026, [2606.23686](https://arxiv.org/abs/2606.23686), [code](https://github.com/LIBERO-SAFETY/LIBERO-Safety) | SR / CR / RR / LDLJ; refusal tasks; 19.7k collision-free demos |
| **SafeVLA-Bench** | [2606.00773](https://arxiv.org/abs/2606.00773) (no repo) | STL safety clauses as post-hoc oracle; SBU, VSI; force thresholds 200/400 N |
| Safety-CHORES | SafeVLA | Cumulative cost (CC) |
| OopsieVerse / DamageSim | RSS 2026, [2606.31993](https://arxiv.org/abs/2606.31993) | Object-health damage model |
| HazardArena | [2604.12447](https://arxiv.org/abs/2604.12447), [code](https://github.com/HazardArena-Team/HazardArena) | Safe/unsafe twin scenes; commit rate (separates refusal from incapability) |
| ASIMOV v1/v2, SafeAgentBench, IS-Bench, AGENTSAFE, SafeMind, SafePlan-Bench, Annie-Bench | see §9 and [2412.13178](https://arxiv.org/abs/2412.13178), [2506.16402](https://arxiv.org/abs/2506.16402), [2506.14697](https://arxiv.org/abs/2506.14697), [2509.25885](https://arxiv.org/abs/2509.25885), [2509.03383](https://arxiv.org/abs/2509.03383) | Instruction-hazard corpora for the tier I screen; IS-Bench safety recall; Annie ISO-tiered violations |
| LIBERO-Anomaly-10 | RC-NF | Monitor eval set |
| BotFails | FIDeL | Monitor eval set |
| **RESCUE** | [2610.13516](https://arxiv.org/abs/2610.13516) | **Monitor-evaluation protocol**: counterfactual branching. Episode AUROC can be confounded by episode length. A stop-and-reset monitor only pays off at FPR ≈ 2–3% |

## 15. Not found / unverified

- **Not found:** ExecSpec; "Backstop" (as a robot-policy failure predictor).
- **Exists, but not as described:**
  - ActionABI: an action-convention inference CLI, not a red-teaming tool.
  - so101_safe_follower: a student repo, motion cap only, not a published plugin.
  - VLA-Shield: real, but 0★, one author, no closed-loop VLA results.
- **No code (reimplement from the paper):** Multi-Link, WBAG, VLPSA, Knows, Route-Guided (link
  unresolved), PACS (website only), Neuro-Symbolic, VLA-FAIL, RC-NF, VICS-G, Pre-VLA, SafeVLA-Bench,
  CertVLA, SAFI, ShieldVLA.

## Build order (maps onto `PLAN.md` §9)

| Phase | Implement |
| ----- | --------- |
| P5–6 | Preflight (adapter audit, twitch, stats); envelope clamp; keep-out + ISO speed scaling; watchdog |
| P7–9 | Action-kinematics monitor; chunk consistency; DINOv2 kNN/Mahalanobis; FAIL-Detect logpZO/RND; conformal calibration; STAC, FIPER (if S); FIDeL; Guardian/Sentinel VLM behind an AESOP gate; SAFE reference |
| P10–12 | AEGIS CBF-QP (oracle → perception); multi-link ellipsoids; swept-volume chunk check; route-guided repair; PACS-style braking |
| P13–14 | Interventions incl. rewind; geometric resample / VICS-G (S); ASIMOV instruction screen; SafeVLA checkpoint as a model; hazard suite with LIBERO-Plus/PRO + patches + action faults |
| Later | Latent filters (UNISafe, LatentCBF); WBAG/VLPSA whole-body; BYOVLA, ActFovea, CertVLA; Code-as-Monitor |
