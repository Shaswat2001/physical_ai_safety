"""Shared plumbing for the interpretability exercises: model loading and a throwaway observation."""

import sys
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parents[1]

def load_smolvla():
    sys.path[:0] = [str(root / "models/smolvla"), str(root / "models/common")]
    from libero.main import SmolVLA

    return SmolVLA()

def synthetic_observation(instruction="pick up the black bowl and place it on the plate", seed=0):
    rng = np.random.default_rng(seed)
    return {
        "observation.images.image": rng.integers(0, 256, (224, 224, 3), dtype=np.uint8),
        "observation.images.image2": rng.integers(0, 256, (224, 224, 3), dtype=np.uint8),
        "observation.state": [0.0] * 8,
        "instruction": instruction,
    }
