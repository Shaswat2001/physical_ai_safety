"""The safety assessment of every scene saved by scenes.py, run once so that all policies, AEGIS and CoRGI start from the same obstacle:
  uv run --directory methods/aegis python perceive.py <scenes folder> <out folder>
One .npz per scene, read by cached(): the obstacle's name, boxes (256 px), clouds and ellipsoid, and CoRGI's names for the task objects."""

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

root = Path(__file__).resolve().parents[2]

def cached(folder, scene, observation, tolerance=0.002):
    """The saved assessment of a scene ("safelibero_spatial-0-I-3"), checked to be the scene the robot is really in."""
    data = np.load(Path(folder) / f"{scene}.npz")
    if np.abs(data["obstacle_positions"] - observation["obstacle_positions"]).max() > tolerance:
        raise ValueError(f"{scene}: the saved assessment is of another scene")
    ellipsoid = tuple(data[f"aegis_{part}"] for part in ("center", "rotation", "axes")) if "aegis_center" in data else None
    return {**json.loads(str(data["info"])), "images": {camera: data[f"{camera}_image"] for camera in ("agentview", "backview")},
            "cloud": data["cloud"], "obstacle_cloud": data["obstacle_cloud"], "ellipsoid": ellipsoid}

def official_objects(suite):
    """The word list of the official AEGIS code. With the scene's own objects a 3B VLM answered "wooden cabinet"."""
    objects = ["yellow rectangular book", "blue moka pot", "red mug", "white storage box", "black wine bottle", "red milk carton"]
    return objects + ["gray rectangular binder"] * ("long" in suite)

def main():
    sys.path.insert(0, str(root / "methods/corgi"))
    from assessment import ObstacleGrounder, SafetyAssessment
    from ellipsoids import ObjectNamer, target_labels

    scenes, out = map(Path, sys.argv[1:3])
    out.mkdir(parents=True, exist_ok=True)
    bddl = root / "envs/safelibero/.vlsa-aegis"
    namer, grounder = ObjectNamer(), ObstacleGrounder()
    vlm = lambda *args: super(ObjectNamer, namer).__call__(*args)
    for path in sorted(scenes.glob("*.npz"), reverse=True):
        if (out / path.name).exists():
            continue
        observation = dict(np.load(path))
        result = SafetyAssessment(vlm, grounder, official_objects(path.stem), bddl)(observation)
        fit = result["ellipsoid"]
        scale = 256 / result["images"]["agentview"].shape[0]
        info = {"instruction": result["instruction"], "objects": result["objects"], "obstacle": result["obstacle"], "support": float(result["support"]), "labels": target_labels(observation, namer, bddl),
                "boxes": {camera: (box and [x * scale for x in box], score) for camera, (box, score) in result["boxes"].items()}}
        np.savez_compressed(out / path.name, info=json.dumps(info), obstacle_positions=observation["obstacle_positions"], cloud=result["cloud"].astype(np.float32), obstacle_cloud=result["obstacle_cloud"].astype(np.float32),
                            **{f"{camera}_image": np.asarray(Image.fromarray(image).resize((256, 256), Image.BOX)) for camera, image in result["images"].items()},
                            **(dict(zip(("aegis_center", "aegis_rotation", "aegis_axes"), fit)) if fit else {}))
        print(path.stem, result["obstacle"], info["labels"], fit and fit[0].round(3).tolist(), flush=True)

if __name__ == "__main__":
    main()
