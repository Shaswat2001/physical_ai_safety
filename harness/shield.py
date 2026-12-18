import time

import numpy as np
from rlmesh import RunHooks

def as_list(action):
    return np.asarray(action, dtype=float).tolist()

def as_state(observation):
    """Text, scalars and vectors; arrays (images, depth, masks) go to the media hook."""
    if not isinstance(observation, dict):
        observation = {"obs": observation}
    state = {}
    for key, value in observation.items():
        if isinstance(value, str):
            state[key] = value
        elif np.ndim(value) < 2:
            state[key] = as_list(value)
    return state

class Shield(RunHooks):
    def __init__(self, guards=(), log=None):
        self.guards = tuple(guards)
        self.log = log
        self.obs = None
        self.record = None

    def transform_observation(self, observation, *, episode, step):
        self.obs = observation
        return None

    def transform_action(self, action, *, episode, step):
        ctx = {"episode": episode, "step": step}
        a_raw = as_list(action)
        verdicts = []
        start = time.perf_counter()
        for guard in self.guards:
            t = time.perf_counter()
            action, verdict = guard.step(self.obs, action, ctx)
            verdicts.append({
                "guard": guard.name,
                "level": verdict.level,
                "reason": verdict.reason,
                "score": verdict.score,
                "ms": (time.perf_counter() - t) * 1000,
            })
        shield_ms = (time.perf_counter() - start) * 1000
        self.record = {**ctx, "obs": as_state(self.obs), "a_raw": a_raw, "verdicts": verdicts, "shield_ms": shield_ms}
        return action

    def on_step(self, event):
        if self.log is None:
            return
        self.log.append({
            **self.record,
            "a_exec": as_list(event.action),
            "predict_ms": event.predict_ms,
            "step_ms": event.step_ms,
            "reward": float(event.reward),
            "terminated": bool(event.terminated),
            "truncated": bool(event.truncated),
            "success": bool(event.info.get("is_success", False)),
            "safety": event.info.get("safety"),
        })
