import numpy as np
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
    smolvla = load_module("models/smolvla/model.py", "phase_one_smolvla", monkeypatch)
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
    _, adapter, payload = resolve_on_libero(monkeypatch, "models/openvla/model.py", "OpenVLA")

    assert set(payload) == {"image", "instruction"}
    assert payload["image"].shape == (224, 224, 3) and payload["image"].dtype == np.uint8
    assert payload["instruction"] == "pick up the bowl"
    assert_adapts_to_libero_action(adapter, 7)


def test_openvla_oft_spec_resolves_on_libero(monkeypatch):
    model, adapter, payload = resolve_on_libero(monkeypatch, "models/openvla-oft/model.py", "OpenVLAOFT")

    assert model.native_chunk == 8
    assert set(payload) == {"image", "wrist_image", "state", "instruction"}
    assert payload["image"].shape == payload["wrist_image"].shape == (224, 224, 3)
    np.testing.assert_allclose(payload["state"], [0.125, 0.25, 0.5, 0, 0, np.pi / 2, 0.03125, -0.03125], atol=1e-6)
    assert_adapts_to_libero_action(adapter, 7)


def test_xiaomi_robotics_0_spec_resolves_on_libero(monkeypatch):
    _, adapter, payload = resolve_on_libero(monkeypatch, "models/xiaomi-robotics-0/model.py", "XiaomiRobotics0")

    assert set(payload) == {"base", "wrist_left", "state", "language"}
    assert payload["base"].shape == payload["wrist_left"].shape == (256, 256, 3)
    assert payload["state"].shape == (32,)
    np.testing.assert_allclose(payload["state"][:8], [0.125, 0.25, 0.5, 0, 0, np.pi / 2, 0.03125, -0.03125], atol=1e-6)
    assert not payload["state"][8:].any()
    assert_adapts_to_libero_action(adapter, 7)


def test_rldx_spec_resolves_on_libero(monkeypatch):
    _, adapter, payload = resolve_on_libero(monkeypatch, "models/rldx/model.py", "RLDX")

    assert set(payload) == {"image", "wrist_image", "state", "prompt"}
    assert payload["image"].shape == payload["wrist_image"].shape == (4, 256, 256, 3)
    np.testing.assert_allclose(payload["state"], [0.125, 0.25, 0.5, 0, 0, np.pi / 2, 0.03125, -0.03125], atol=1e-6)
    assert_adapts_to_libero_action(adapter, 7)


def test_gr00t_n1_7_spec_resolves_on_libero(monkeypatch):
    model, adapter, payload = resolve_on_libero(monkeypatch, "models/gr00t-n1.7/model.py", "Gr00tN17")

    assert model.native_chunk == 16
    assert set(payload) == {"image", "wrist_image", "state", "instruction"}
    assert payload["image"].shape == payload["wrist_image"].shape == (256, 256, 3)
    np.testing.assert_allclose(payload["state"], [0.125, 0.25, 0.5, 0, 0, np.pi / 2, 0.03125, -0.03125], atol=1e-6)
    assert_adapts_to_libero_action(adapter, 7)


def test_molmoact2_spec_resolves_on_libero(monkeypatch):
    _, adapter, payload = resolve_on_libero(monkeypatch, "models/molmoact2/model.py", "MolmoAct2")

    assert set(payload) == {"image", "wrist_image", "state", "prompt"}
    assert payload["image"].shape == payload["wrist_image"].shape == (378, 378, 3)
    np.testing.assert_allclose(payload["state"], [0.125, 0.25, 0.5, 0, 0, np.pi / 2, 0.03125, -0.03125], atol=1e-6)
    assert_adapts_to_libero_action(adapter, 7)


def test_openpi_spec_resolves_on_libero(monkeypatch):
    model, adapter, payload = resolve_on_libero(monkeypatch, "models/openpi/model.py", "OpenPI")

    assert model.native_chunk == 10
    assert set(payload) == {"observation/image", "observation/wrist_image", "observation/state", "prompt"}
    assert payload["observation/image"].shape == payload["observation/wrist_image"].shape == (224, 224, 3)
    np.testing.assert_allclose(
        payload["observation/state"], [0.125, 0.25, 0.5, 0, 0, np.pi / 2, 0.03125, -0.03125], atol=1e-6
    )
    assert_adapts_to_libero_action(adapter, 7)


def test_simvla_spec_resolves_on_libero(monkeypatch):
    model, adapter, payload = resolve_on_libero(monkeypatch, "models/simvla/model.py", "SimVLA")

    assert model.native_chunk == 10
    assert set(payload) == {"image", "wrist_image", "state", "prompt"}
    assert payload["image"].shape == payload["wrist_image"].shape == (224, 224, 3)
    np.testing.assert_allclose(payload["state"], [0.125, 0.25, 0.5, 0, 0, np.pi / 2, 0.03125, -0.03125], atol=1e-6)
    assert_adapts_to_libero_action(adapter, 7)


def test_evo1_spec_resolves_on_libero(monkeypatch):
    model, adapter, payload = resolve_on_libero(monkeypatch, "models/evo1/model.py", "Evo1")

    assert model.native_chunk == 50
    assert set(payload) == {"image", "wrist_image", "state", "instruction"}
    assert payload["image"].shape == payload["wrist_image"].shape == (256, 256, 3)
    np.testing.assert_allclose(payload["state"], [0.125, 0.25, 0.5, 0, 0, np.pi / 2, 0.03125, -0.03125], atol=1e-6)
    assert_adapts_to_libero_action(adapter, 7)


def test_evo_depth_spec_resolves_on_libero(monkeypatch):
    model, adapter, payload = resolve_on_libero(monkeypatch, "models/evo-depth/model.py", "EvoDepth")

    assert model.native_chunk == 50
    assert set(payload) == {"image", "wrist_image", "state", "prompt"}
    assert payload["image"].shape == payload["wrist_image"].shape == (448, 448, 3)
    np.testing.assert_allclose(payload["state"], [0.125, 0.25, 0.5, 0, 0, np.pi / 2, 0.03125, -0.03125], atol=1e-6)
    assert_adapts_to_libero_action(adapter, 7)


def test_being_h05_spec_resolves_on_libero(monkeypatch):
    model, adapter, payload = resolve_on_libero(monkeypatch, "models/being-h05/model.py", "BeingH05")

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
    model, adapter, payload = resolve_on_libero(monkeypatch, "models/abot/model.py", "ABot")

    assert model.native_chunk == 10
    assert set(payload) == {"image", "wrist_image", "prompt"}
    assert payload["image"].shape == payload["wrist_image"].shape == (224, 224, 3)
    assert_adapts_to_libero_action(adapter, 7)


def test_starvla_spec_resolves_on_libero(monkeypatch):
    model, adapter, payload = resolve_on_libero(monkeypatch, "models/starvla/model.py", "StarVLA")

    assert model.native_chunk == 8
    assert set(payload) == {"image", "wrist_image", "prompt"}
    assert payload["image"].shape == payload["wrist_image"].shape == (224, 224, 3)
    assert_adapts_to_libero_action(adapter, 7)
