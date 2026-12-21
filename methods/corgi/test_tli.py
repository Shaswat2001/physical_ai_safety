import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from tli import TLI, Adapter, reference, train

@pytest.fixture(scope="module")
def smolvla():
    root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(root / "models/smolvla/libero"), str(root / "models/common")]
    from main import SmolVLA

    rng = np.random.default_rng(0)
    images = {key: rng.integers(0, 255, (224, 224, 3), dtype=np.uint8) for key in ("observation.images.image", "observation.images.image2")}
    return SmolVLA(), {**images, "observation.state": rng.normal(size=8).astype(np.float32), "instruction": "put the bowl on the plate"}

def test_adapter_maps_padded_tail_and_context_to_chunk_latent():
    tail, mask = reference(torch.arange(50.0)[:, None].expand(50, 7), 10)
    assert tail[39, 0] == 49 and (tail[40:] == 49).all() and mask[:40].all() and mask.sum() == 40
    assert Adapter(features=12)(tail[None], mask[None], torch.randn(1, 12)).shape == (1, 50, 32)

def test_smolvla_generates_the_same_chunk_from_the_same_latent(smolvla):
    model, observation = smolvla
    latent = torch.randn(50, 32)
    model.initialize = lambda _: latent
    first, second = model.predict_chunk(observation), model.predict_chunk(observation)
    model.initialize = None
    assert np.array_equal(first, second) and not np.array_equal(model.predict_chunk(observation), first)

def test_inverted_chunk_regenerates_the_chunk(smolvla):
    model, observation = smolvla
    with torch.no_grad():
        context = model.context(observation)
        chunk = model.flow(context, torch.randn(1, 50, 32, device=model.policy.config.device))
        again = model.flow(context, model.flow(context, chunk, invert=True))
    assert context[0].shape == (2880,) and (again - chunk)[..., :7].abs().mean() < 0.1

def test_tli_starts_from_noise_then_from_the_previous_tail(smolvla, tmp_path):
    model, observation = smolvla
    adapter = Adapter(features=2880)
    torch.save({"config": adapter.config, "weights": adapter.state_dict(), "executed": 10}, tmp_path / "tli.pt")
    model.initialize, model.chunk = TLI(model, tmp_path / "tli.pt"), None
    assert model.initialize(observation) is None
    previous = model.predict_chunk(observation)
    first = model.predict_chunk(observation)
    model.chunk = previous
    assert np.array_equal(model.predict_chunk(observation), first)

def test_training_always_saves_a_checkpoint_with_its_execution_horizon(smolvla, tmp_path):
    model, observation = smolvla
    part = {"tail": torch.randn(2, 50, 7), "mask": torch.ones(2, 50), "features": torch.randn(2, 2880), "target": torch.randn(2, 50, 32), "demo": torch.randn(2, 50, 7)}
    torch.save({"train": part, "val": {**{key: value[:1] for key, value in part.items()}, "observations": [observation]}, "executed": 10}, tmp_path / "cache.pt")
    train(model, tmp_path / "cache.pt", tmp_path / "tli.pt", updates=1, every=100, batch=2)
    assert torch.load(tmp_path / "tli.pt")["executed"] == 10
