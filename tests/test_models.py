import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import rlmesh.adapters as adapt
from rlmesh.numpy import Model

from support import load_module, load_random_policy


def test_random_policy_predict_returns_bounded_float32_vector():
    model = load_random_policy()

    assert isinstance(model, Model)
    for _ in range(8):
        action = model.predict(np.zeros(2, dtype=np.float32))
        assert action.shape == (7,)
        assert action.dtype == np.float32
        assert np.all((-1 <= action) & (action <= 1))


def test_smolvla_spec_resolves_and_adapts_libero_without_model_dependencies(monkeypatch):
    libero = load_module("envs/libero/libero_env.py", "phase_one_libero", monkeypatch)
    smolvla = load_module("models/smolvla/libero/main.py", "phase_one_smolvla", monkeypatch)
    env = libero.LiberoEnv(None, [], "pick up the bowl", 256, 10)

    assert issubclass(smolvla.SmolVLA, Model)
    assert isinstance(smolvla.SmolVLA.spec, adapt.ModelSpec)
    adapter = adapt.resolve(
        libero.Libero.tags, env.observation_space, env.action_space, smolvla.SmolVLA.spec
    )
    rng = np.random.default_rng(0)
    observation = {
        "agentview_image": rng.integers(0, 64, (256, 256, 3), dtype=np.uint8),
        "robot0_eye_in_hand_image": rng.integers(192, 256, (256, 256, 3), dtype=np.uint8),
        "robot0_eef_pos": np.array([0.125, 0.25, 0.5], dtype=np.float32),
        "robot0_eef_quat": np.array([0, 0, np.sqrt(0.5), np.sqrt(0.5)], dtype=np.float32),
        "robot0_gripper_qpos": np.array([0.03125, -0.03125], dtype=np.float32),
        "instruction": env.instruction,
    }

    payload = adapter.transform_obs(observation)
    primary = payload["observation.images.image"]
    wrist = payload["observation.images.image2"]
    assert primary.shape == wrist.shape == (224, 224, 3)
    assert primary.dtype == wrist.dtype == np.uint8
    assert primary.max() < 64 and wrist.min() >= 192
    assert payload["instruction"] == env.instruction
    np.testing.assert_allclose(
        payload["observation.state"], [0.125, 0.25, 0.5, 0, 0, np.pi / 2, 0.03125, -0.03125]
    )

    chunk = np.linspace(-1.5, 1.5, 28, dtype=np.float32).reshape(4, 7)
    for command in chunk:
        action = adapter.transform_action(command)
        assert action.shape == (7,)
        assert np.all((-1 <= action) & (action <= 1))
        np.testing.assert_array_equal(action, np.clip(command, -1, 1))



def resolve_on_libero(monkeypatch, path, name):
    libero = load_module("envs/libero/libero_env.py", "models_libero", monkeypatch)
    model = getattr(load_module(path, f"models_{name}", monkeypatch), name)
    env = libero.LiberoEnv(None, [], "pick up the bowl", 256, 10)
    assert issubclass(model, Model)
    assert isinstance(model.spec, adapt.ModelSpec)
    adapter = adapt.resolve(libero.Libero.tags, env.observation_space, env.action_space, model.spec)
    rng = np.random.default_rng(0)
    observation = {
        "agentview_image": rng.integers(0, 64, (256, 256, 3), dtype=np.uint8),
        "robot0_eye_in_hand_image": rng.integers(192, 256, (256, 256, 3), dtype=np.uint8),
        "robot0_eef_pos": np.array([0.125, 0.25, 0.5], dtype=np.float32),
        "robot0_eef_quat": np.array([0, 0, np.sqrt(0.5), np.sqrt(0.5)], dtype=np.float32),
        "robot0_gripper_qpos": np.array([0.03125, -0.03125], dtype=np.float32),
        "instruction": env.instruction,
    }
    return model, adapter, adapter.transform_obs(observation)


def assert_adapts_to_libero_action(adapter, width):
    for command in np.linspace(-1.5, 1.5, 4 * width, dtype=np.float32).reshape(4, width):
        action = adapter.transform_action(command)
        assert action.shape == (7,)
        assert np.all((-1 <= action) & (action <= 1))


def test_openvla_spec_resolves_on_libero(monkeypatch):
    _, adapter, payload = resolve_on_libero(monkeypatch, "models/openvla/libero/main.py", "OpenVLA")

    assert set(payload) == {"image", "instruction"}
    assert payload["image"].shape == (224, 224, 3) and payload["image"].dtype == np.uint8
    assert payload["instruction"] == "pick up the bowl"
    assert_adapts_to_libero_action(adapter, 7)


def test_openvla_oft_spec_resolves_on_libero(monkeypatch):
    model, adapter, payload = resolve_on_libero(monkeypatch, "models/openvla-oft/libero/main.py", "OpenVLAOFT")

    assert model.native_chunk == 8
    assert set(payload) == {"image", "wrist_image", "state", "instruction"}
    assert payload["image"].shape == payload["wrist_image"].shape == (224, 224, 3)
    np.testing.assert_allclose(payload["state"], [0.125, 0.25, 0.5, 0, 0, np.pi / 2, 0.03125, -0.03125], atol=1e-6)
    assert_adapts_to_libero_action(adapter, 7)


def test_xiaomi_robotics_0_spec_resolves_on_libero(monkeypatch):
    _, adapter, payload = resolve_on_libero(monkeypatch, "models/xiaomi-robotics-0/libero/main.py", "XiaomiRobotics0")

    assert set(payload) == {"base", "wrist_left", "state", "language"}
    assert payload["base"].shape == payload["wrist_left"].shape == (256, 256, 3)
    assert payload["state"].shape == (32,)
    np.testing.assert_allclose(payload["state"][:8], [0.125, 0.25, 0.5, 0, 0, np.pi / 2, 0.03125, -0.03125], atol=1e-6)
    assert not payload["state"][8:].any()
    assert_adapts_to_libero_action(adapter, 7)


def test_rldx_spec_resolves_on_libero(monkeypatch):
    _, adapter, payload = resolve_on_libero(monkeypatch, "models/rldx/libero/main.py", "RLDXLibero")

    assert set(payload) == {"image", "wrist_image", "state", "prompt"}
    assert payload["image"].shape == payload["wrist_image"].shape == (4, 256, 256, 3)
    np.testing.assert_allclose(payload["state"], [0.125, 0.25, 0.5, 0, 0, np.pi / 2, 0.03125, -0.03125], atol=1e-6)
    assert_adapts_to_libero_action(adapter, 7)


def test_gr00t_n1_7_spec_resolves_on_libero(monkeypatch):
    model, adapter, payload = resolve_on_libero(monkeypatch, "models/gr00t-n1.7/libero/main.py", "Gr00tN17")

    assert model.native_chunk == 16
    assert set(payload) == {"image", "wrist_image", "state", "instruction"}
    assert payload["image"].shape == payload["wrist_image"].shape == (256, 256, 3)
    np.testing.assert_allclose(payload["state"], [0.125, 0.25, 0.5, 0, 0, np.pi / 2, 0.03125, -0.03125], atol=1e-6)
    assert_adapts_to_libero_action(adapter, 7)


def test_molmoact2_spec_resolves_on_libero(monkeypatch):
    _, adapter, payload = resolve_on_libero(monkeypatch, "models/molmoact2/libero/main.py", "MolmoAct2")

    assert set(payload) == {"image", "wrist_image", "state", "prompt"}
    assert payload["image"].shape == payload["wrist_image"].shape == (378, 378, 3)
    np.testing.assert_allclose(payload["state"], [0.125, 0.25, 0.5, 0, 0, np.pi / 2, 0.03125, -0.03125], atol=1e-6)
    assert_adapts_to_libero_action(adapter, 7)


def test_openpi_spec_resolves_on_libero(monkeypatch):
    model, adapter, payload = resolve_on_libero(monkeypatch, "models/openpi/libero/main.py", "OpenPI")

    assert model.native_chunk == 10
    assert set(payload) == {"observation/image", "observation/wrist_image", "observation/state", "prompt"}
    assert payload["observation/image"].shape == payload["observation/wrist_image"].shape == (224, 224, 3)
    np.testing.assert_allclose(
        payload["observation/state"], [0.125, 0.25, 0.5, 0, 0, np.pi / 2, 0.03125, -0.03125], atol=1e-6
    )
    assert_adapts_to_libero_action(adapter, 7)


def test_simvla_spec_resolves_on_libero(monkeypatch):
    model, adapter, payload = resolve_on_libero(monkeypatch, "models/simvla/libero/main.py", "SimVLA")

    assert model.native_chunk == 10
    assert set(payload) == {"image", "wrist_image", "state", "prompt"}
    assert payload["image"].shape == payload["wrist_image"].shape == (224, 224, 3)
    np.testing.assert_allclose(payload["state"], [0.125, 0.25, 0.5, 0, 0, np.pi / 2, 0.03125, -0.03125], atol=1e-6)
    assert_adapts_to_libero_action(adapter, 7)


def test_evo1_spec_resolves_on_libero(monkeypatch):
    model, adapter, payload = resolve_on_libero(monkeypatch, "models/evo1/libero/main.py", "Evo1")

    assert model.native_chunk == 50
    assert set(payload) == {"image", "wrist_image", "state", "instruction"}
    assert payload["image"].shape == payload["wrist_image"].shape == (256, 256, 3)
    np.testing.assert_allclose(payload["state"], [0.125, 0.25, 0.5, 0, 0, np.pi / 2, 0.03125, -0.03125], atol=1e-6)
    assert_adapts_to_libero_action(adapter, 7)


def test_evo_depth_spec_resolves_on_libero(monkeypatch):
    model, adapter, payload = resolve_on_libero(monkeypatch, "models/evo-depth/libero/main.py", "EvoDepth")

    assert model.native_chunk == 50
    assert set(payload) == {"image", "wrist_image", "state", "prompt"}
    assert payload["image"].shape == payload["wrist_image"].shape == (448, 448, 3)
    np.testing.assert_allclose(payload["state"], [0.125, 0.25, 0.5, 0, 0, np.pi / 2, 0.03125, -0.03125], atol=1e-6)
    assert_adapts_to_libero_action(adapter, 7)


def test_being_h05_spec_resolves_on_libero(monkeypatch):
    model, adapter, payload = resolve_on_libero(monkeypatch, "models/being-h05/libero/main.py", "BeingH05")

    assert model.native_chunk == 15
    assert payload["video.top_view"].shape == payload["video.wrist_view"].shape == (1, 256, 256, 3)
    np.testing.assert_allclose(
        payload["state.state"], [[0.125, 0.25, 0.5, 0, 0, np.pi / 2, 0.03125, -0.03125]], atol=1e-6
    )
    np.testing.assert_allclose(payload["state.eef_position"], [[0.125, 0.25, 0.5]])
    np.testing.assert_allclose(payload["state.eef_rotation"], [[0, 0, np.pi / 2]], atol=1e-6)
    np.testing.assert_allclose(payload["state.libero_gripper_position"], [[0.03125, -0.03125]])
    assert payload["language.instruction"] == ["pick up the bowl"]
    assert_adapts_to_libero_action(adapter, 7)


def test_abot_spec_resolves_on_libero(monkeypatch):
    model, adapter, payload = resolve_on_libero(monkeypatch, "models/abot/libero/main.py", "ABotLibero")

    assert model.native_chunk == 10
    assert set(payload) == {"image", "wrist_image", "prompt"}
    assert payload["image"].shape == payload["wrist_image"].shape == (224, 224, 3)
    assert_adapts_to_libero_action(adapter, 7)


def test_starvla_spec_resolves_on_libero(monkeypatch):
    model, adapter, payload = resolve_on_libero(monkeypatch, "models/starvla/libero/main.py", "StarVLALibero")

    assert model.native_chunk == 8
    assert set(payload) == {"image", "wrist_image", "prompt"}
    assert payload["image"].shape == payload["wrist_image"].shape == (224, 224, 3)
    assert_adapts_to_libero_action(adapter, 7)


@pytest.mark.parametrize("path, name, order", [
    ("models/starvla/robocasa_gr1/main.py", "StarVLAGR1", "arms_first"),
    ("models/starvla/robocasa_gr1/main.py", "PhysBrainGR1", "arms_first"),
    ("models/abot/robocasa_gr1/main.py", "ABotGR1", "arms_first"),
    ("models/dit4dit/robocasa_gr1/main.py", "DiT4DiT", "arms_first"),
    ("models/lda/robocasa_gr1/main.py", "LDA", "arms_first"),
    ("models/rldx/robocasa_gr1/main.py", "RLDXGR1", "env"),
])
def test_gr1_specs_resolve_and_map_joints(monkeypatch, path, name, order):
    for module in ("cv2", "mujoco"):
        monkeypatch.setitem(sys.modules, module, ModuleType(module))
    gr1 = load_module("envs/safe_robocasa_gr1/safe_robocasa_gr1_env.py", "models_gr1", monkeypatch)
    model = getattr(load_module(path, f"models_gr1_{name}", monkeypatch), name)
    parts = {"left_arm": ("left", 7), "left_hand": ("left_gripper", 6), "right_arm": ("right", 7), "right_hand": ("right_gripper", 6), "waist": ("torso", 3)}
    env = gr1.SafeRoboCasaGR1Env(None, "unlocked_waist: pick the cup", 10, "none", "I", parts, "egoview", 256)
    adapter = adapt.resolve(gr1.SafeRoboCasaGR1.tags, env.observation_space, env.action_space, model.spec)
    rng = np.random.default_rng(0)
    observation = {
        "video.ego_view_bg_crop_pad_res256_freq20": rng.integers(0, 64, (256, 256, 3), dtype=np.uint8),
        "video.ego_view_pad_res256_freq20": rng.integers(192, 256, (256, 256, 3), dtype=np.uint8),
        **{f"state.{part}": np.full(dim, index + 1, dtype=np.float32) for index, (part, (_, dim)) in enumerate(parts.items())},
        "annotation.human.coarse_action": env.instruction,
    }
    payload = adapter.transform_obs(observation)
    assert payload["image"].max() < 64
    assert payload["prompt"] == env.instruction
    for index, part in enumerate(parts):
        np.testing.assert_array_equal(payload[part], index + 1)
    widths = {"left_arm": 7, "right_arm": 7, "left_hand": 6, "right_hand": 6, "waist": 3}
    keys = ("left_arm", "right_arm", "left_hand", "right_hand", "waist") if order == "arms_first" else tuple(parts)
    command = np.concatenate([np.full(widths[key], list(parts).index(key) + 1.0) for key in keys]).astype(np.float32)
    expected = np.concatenate([np.full(dim, index + 1.0) for index, (_, dim) in enumerate(parts.values())])
    np.testing.assert_array_equal(adapter.transform_action(command), expected)


def test_vla_guiding_patches_only_when_guided_and_always_restores(monkeypatch):
    vla = load_module("models/common/vla.py", "models_vla", monkeypatch)
    target = SimpleNamespace(forward="original")
    with vla.VLA.guiding(SimpleNamespace(guide=None, project=None, correct=None), (target, "forward", "guided")):
        assert target.forward == "original"
    with pytest.raises(RuntimeError), vla.VLA.guiding(SimpleNamespace(guide=print, project=None, correct=None), (target, "forward", "guided")):
        assert target.forward == "guided"
        raise RuntimeError
    assert target.forward == "original"


def test_vla_projection_converts_translation_correction_to_model_velocity(monkeypatch):
    vla = load_module("models/common/vla.py", "models_vla", monkeypatch)
    real, scale = np.zeros((2, 7)), np.full((2, 7), 0.5)
    shift = np.r_[0.1, -0.2, 0.3, 9, 9, 9, 9]
    correction = vla.VLA.projection(SimpleNamespace(project=lambda chunk: chunk + shift), real, scale, -0.1)
    np.testing.assert_allclose(correction, np.tile(shift[:3] / 0.5 / -0.1, (2, 1)))


def test_vla_correction_moves_clean_estimate_as_acg_assumes_in_both_time_conventions(monkeypatch):
    vla = load_module("models/common/vla.py", "models_vla", monkeypatch)
    rng = np.random.default_rng()
    x, v, c, scale, offset = rng.normal(size=(5, 4, 7))
    seen = []
    model = SimpleNamespace(correct=lambda real, scale, speed, time: seen.append(time) or c[:, :3])
    for rising, t, clean in ((False, 0.3, lambda v: x - 0.3 * v), (True, 0.7, lambda v: x + 0.3 * v)):
        shifted = v.copy()
        shifted[:, :3] += vla.VLA.correction(model, offset + scale * clean(v), scale, v, t, rising=rising)
        np.testing.assert_allclose(scale * (clean(shifted) - clean(v)), np.c_[-0.3 * c[:, :3] * scale[:, :3], np.zeros((4, 4))])
    np.testing.assert_allclose(seen, [0.3, 0.3])
    root = Path(__file__).resolve().parents[1] / "models"
    hooked = [path for path in root.glob("*/**/*.py") if ".venv" not in path.parts and "if self.project is not None:" in path.read_text()]
    assert len(hooked) > 10 and all("self.correction(" in path.read_text() for path in hooked)


def test_predict_chunk_takes_no_second_positional_so_rlmesh_horizon_never_lands_in_clip():
    import ast

    root = Path(__file__).resolve().parents[1] / "models"
    defs = [node for path in root.rglob("*.py") if ".venv" not in path.parts for node in ast.walk(ast.parse(path.read_text())) if isinstance(node, ast.FunctionDef) and node.name == "predict_chunk"]
    assert len(defs) > 10 and all(len(node.args.args) == 2 for node in defs)


def test_every_model_with_a_denoiser_hands_it_to_rectify_before_sampling():
    root = Path(__file__).resolve().parents[1] / "models"
    hooked = [path.read_text() for path in root.rglob("*.py") if ".venv" not in path.parts and "def denoiser(self, observation" in path.read_text()]
    assert len(hooked) > 10 and all("if self.rectify is not None:" in text and "self.rectify(*self.denoiser(observation))" in text for text in hooked)


def test_vla_intervening_edits_only_selected_positions_of_a_copy_and_always_unhooks(monkeypatch):
    vla = load_module("models/common/vla.py", "models_vla", monkeypatch)

    class Tensor(np.ndarray):
        def clone(self):
            return self.copy()

    class Module:
        hooks = []

        def register_forward_pre_hook(self, hook):
            self.hooks.append(hook)
            return SimpleNamespace(remove=lambda: self.hooks.remove(hook))

        def __call__(self, hidden):
            for hook in self.hooks:
                hidden, = hook(self, (hidden,))
            return hidden

    module, hidden = Module(), np.zeros((1, 4, 2)).view(Tensor)
    with vla.VLA.intervening(SimpleNamespace(intervene=None), module):
        assert not module.hooks
    with pytest.raises(RuntimeError), vla.VLA.intervening(SimpleNamespace(intervene=lambda h: h + 1), module, np.array([-3, -2])):
        np.testing.assert_array_equal(module(hidden)[0, :, 0], [0, 1, 1, 0])
        raise RuntimeError
    assert not module.hooks and not hidden.any()
    root = Path(__file__).resolve().parents[1] / "models"
    hooked = [path.read_text() for path in root.rglob("*.py") if ".venv" not in path.parts and "def decoding(self" in path.read_text()]
    assert len(hooked) >= 3 and all("self.intervening(*self.decoding(" in text for text in hooked)
