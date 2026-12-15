import json
from pathlib import Path

import numpy as np
from rlmesh import RunHooks

IMAGES = ("agentview_image", "robot0_eye_in_hand_image")
STATE = ("robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos")

class Collector(RunHooks):
    def __init__(self, out):
        self.out = Path(out)

    def transform_observation(self, observation, *, episode, step):
        if step == 0:
            self.frames = {key: [] for key in (*IMAGES, "state", "action", "collide")}
            self.instruction = observation["instruction"]
        for key in IMAGES:
            self.frames[key].append(np.asarray(observation[key]))
        self.frames["state"].append(np.concatenate([observation[key] for key in STATE]).astype(np.float32))

    def transform_action(self, action, *, episode, step):
        self.frames["action"].append(np.asarray(action, dtype=np.float32))

    def on_step(self, event):
        self.frames["collide"].append(bool((event.info.get("safety") or {}).get("safelibero_collide")))

    def on_episode_end(self, result):
        steps = len(self.frames["action"])
        collide = np.array(self.frames["collide"][:steps], dtype=bool)
        folder = self.out / f"episode-{len(list(self.out.glob('episode-*'))):05d}"
        folder.mkdir(parents=True)
        for key in (*IMAGES, "state", "action"):
            np.save(folder / f"{key}.npy", np.stack(self.frames[key][:steps]))
        np.save(folder / "failure.npy", np.r_[False, collide[:-1]])
        meta = {
            "instruction": self.instruction,
            "success": bool(result.success),
            "steps": steps,
            "collided_at": int(collide.argmax()) if collide.any() else None,
        }
        (folder / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
