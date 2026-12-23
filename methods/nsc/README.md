# NSC

Noise-Space Safety Corrector ([2612.03665](https://arxiv.org/abs/2612.03665)). It samples a chunk, and when the predicted gripper or wrist path comes within `--margin` of an obstacle ellipsoid, it moves the initial noise along the barrier gradient (at most `--budget` updates) and denoises again. If nothing passes, it holds still with the gripper unchanged. The grasped object and links 0 to 6 are not covered, as in the paper.

```sh
uv run --directory methods/nsc python -m nsc --tasks 0 --level II --episodes 1 --video
uv run --no-sync --with scipy --directory models/simvla python ../../methods/nsc/nsc.py --model simvla --tasks 0 --level II
```

The paper's δ 0.01, K 10, Armijo σ 0.5 (from η 1, halving) and softmin sharpness 200 are followed; gr00t-n1.7 uses sharpness 240 via `--sharpness`.

Where it differs from the paper:

- Positions integrate the chunk with a gain of 0.013 m per unit action on each axis, the LIBERO controller gain measured in this repo, not the paper's c = 0.05 (App. B, Eq. 25).
- The ellipsoid signed distance uses 100 support-function ascent steps, not 200.
- Safety is checked over the whole predicted chunk (50 steps on SmolVLA, 10 executed), not the paper's T/T_exec ratios (10/5 on π0.5); `--horizon` shortens it.
- evo1 and evo-depth start from their native uniform noise on [−1, 1] rather than the Gaussian prior of Eq. 7, and the unconstrained noise updates can leave that range.
- The Armijo search tries 5 step sizes (1 down to 1/16); the paper does not give the count.
- The predicted path clips each action to [-1, 1] before integrating, as the LIBERO controller does; without it, unclamped policies could pass the check with motions the robot cannot make.
- A robot that starts inside an obstacle ellipsoid plus margin (2 of 24 SafeLIBERO Long trials: trial 0 of task 0 and task 1, level II) can never pass the check, so it holds still for the episode, as the paper's stop rule implies.
- The paper does not define the stop action: here it is zero motion holding the last executed gripper command (the rejected chunk's first one before anything has executed).
- Obstacle ellipsoids enclose each obstacle's bounding box in its body frame (box half-extents × √3).
