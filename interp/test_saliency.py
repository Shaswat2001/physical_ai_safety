"""Run in a model's venv: uv run --with pytest pytest ../../interp/test_saliency.py"""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "models/common"))
from saliency import CAMERAS, render
from vla import VLA, as_images, gradients

class Fake(VLA):
    """Each step commands: x = brightness of cell (3, 5) of the second camera, y = 2 x cell (0, 0) of the first, gripper = its cell (7, 7)."""

    execution_horizon = 2

    def __init__(self, one_by_one=False):
        self.one_by_one = one_by_one
        self.encoder = torch.nn.Conv2d(3, 1, 4, 4, bias=False)
        torch.nn.init.ones_(self.encoder.weight)

    @torch.no_grad()
    def encode(self, images):
        with torch.inference_mode():
            return torch.cat([self.encoder(part) for part in (images.split(1) if self.one_by_one else [images])])[:, 0]

    def denoiser(self, observation):
        f, zero = self.encode(observation), torch.zeros(())
        step = torch.stack([f[1, 3, 5], 2 * f[0, 0, 0], zero, zero, zero, zero, f[0, 7, 7]])
        return lambda noise: step.expand(8, 7), torch.randn(8, 7)

@pytest.mark.parametrize("one_by_one", (False, True))  # cameras encoded as a batch, or in separate calls
def test_each_part_of_the_plan_gets_its_own_map_through_no_grad_code(one_by_one):
    maps = Fake(one_by_one).saliency(torch.rand(3, 3, 64, 64))  # a third, padding view
    where = {name: set(zip(*(axis.tolist() for axis in np.nonzero(grid)))) for name, grid in maps.items()}
    assert where == {"x": {(1, 3, 5)}, "y": {(0, 0, 0)}, "z": set(), "gripper": {(0, 7, 7)}, "xyz": {(1, 3, 5), (0, 0, 0)}}
    assert maps["y"][0, 0, 0] == pytest.approx(2 * maps["x"][1, 3, 5])
    assert maps["x"][1, 3, 5] == pytest.approx(2 * maps["gripper"][0, 7, 7])  # two executed steps add up, the gripper is averaged
    assert torch.is_grad_enabled()

def test_offloading_does_not_change_the_maps():
    images, model = torch.rand(2, 3, 64, 64), Fake()
    kept = model.saliency(images)
    model.offload = True
    assert all(np.array_equal(kept[name], grid) for name, grid in model.saliency(images).items())

def test_smoothing_cancels_slopes_that_flip_sign_with_a_little_noise():
    class Speckled(Fake):
        def denoiser(self, observation):
            f = self.encode(observation)
            x = f[0, 2, 2] + 0.3 * torch.sin(40 * f[0, 9, 9])  # a steady slope of 1, and one that swings between -12 and 12
            return lambda noise: torch.cat([x[None], torch.zeros(6)]).expand(8, 7), None

    images = torch.full((2, 3, 64, 64), 0.5)
    images[:, :, :4, :4], images[:, :, -4:, -4:] = 0, 1  # the pixel range the noise is scaled by
    plain, smooth = (Speckled().saliency(images, samples=n, spread=s)["x"][0] for n, s in ((1, 0), (50, 0.1)))
    assert plain[9, 9] > plain[2, 2] > 0
    assert smooth[9, 9] < 0.5 * plain[9, 9] and smooth[2, 2] == pytest.approx(plain[2, 2])

def test_gradients_run_in_full_precision():
    model = Fake()
    model.encoder.to(torch.bfloat16)
    model.full_precision()
    with gradients(), torch.autocast("cpu", dtype=torch.bfloat16):
        assert model.encoder(torch.rand(1, 3, 64, 64).to(torch.bfloat16)).dtype == torch.float32
        assert not torch.backends.cudnn.allow_tf32 and not torch.backends.cuda.matmul.allow_tf32

def test_maps_of_a_centre_crop_are_placed_in_the_whole_image():
    class Cropped(Fake):
        view = 0.5  # the encoder's 64 pixels are the middle half of a 128 pixel image

    maps = Cropped().saliency(torch.rand(2, 3, 64, 64), samples=1, spread=0)
    assert [axis.tolist() for axis in np.nonzero(maps["y"])] == [[0], [4], [4]]

def test_layout_check_tells_a_misplaced_image():
    class Shuffled(Fake):
        def views(self, x):
            return x.flip(-1)

    x = torch.nn.functional.interpolate(torch.rand(2, 3, 16, 16), scale_factor=4)
    images = x.permute(0, 2, 3, 1).numpy()
    assert Fake().layout_check(x, images) > 0.99 and Shuffled().layout_check(x, images) < 0.5

def test_an_episode_gets_its_own_folder_with_maps_videos_and_chart(tmp_path):
    maps = {name: np.random.default_rng(0).random((3, 2, 16, 16)) for name in ("x", "y", "z", "gripper", "xyz")}
    render(tmp_path, maps, [0, 5, 10], {key: [np.zeros((64, 64, 3), np.uint8)] * 12 for key in CAMERAS}, every=5)
    videos = {f"{name}/{camera}.mp4" for name in maps for camera in ("agentview", "robot0_eye_in_hand")}
    assert {str(path.relative_to(tmp_path)) for path in tmp_path.rglob("*.*")} == videos | {"strength.png"}

def test_gradient_check_agrees_on_a_linear_model():
    measured, predicted, size = Fake().gradient_check(torch.rand(2, 3, 64, 64))
    assert predicted > 0 and measured == pytest.approx(predicted, rel=1e-2) and size == 1e-3

@pytest.mark.parametrize("extra, agrees", ((0, True), (1, False)))  # the true gradient, or twice it
def test_gradient_check_shrinks_the_push_for_a_sharply_bending_model(extra, agrees):
    class Bent(Fake):
        def denoiser(self, observation):
            f = self.encode(observation)[0, 2, 2]
            x = torch.sin(150 * (f + extra * (f - f.detach())))
            return lambda noise: torch.cat([x[None], torch.zeros(6)]).expand(8, 7), None

    model = Bent()
    model.encoder.double()
    measured, predicted, size = model.gradient_check(torch.rand(2, 3, 64, 64, dtype=torch.double, generator=torch.Generator().manual_seed(0)))
    assert size < 1e-3 and (abs(measured - predicted) <= 0.1 * predicted) == agrees

def test_qwen_patches_are_put_back_in_place():
    processing = pytest.importorskip("transformers.models.qwen2_vl.image_processing_qwen2_vl")
    images = np.random.default_rng(0).integers(0, 256, (2, 224, 224, 3), np.uint8)
    processor = processing.Qwen2VLImageProcessor(patch_size=16, do_resize=False, do_normalize=False, do_convert_rgb=False)
    patches = torch.as_tensor(processor(list(images), return_tensors="pt")["pixel_values"]).view(-1, 3, 2, 16, 16)
    restored = as_images(patches, 2) / 2 * 255
    assert np.allclose(restored.permute(0, 2, 3, 1), images, atol=1e-2)
