from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from policy import GaussianFlow

def fake_vla():
    model, model.vlm_with_expert, policy = nn.Module(), nn.Module(), nn.Module()
    model.vlm_with_expert.lm_expert, model.vlm_with_expert.config = nn.Linear(4, 4), SimpleNamespace(text_config=SimpleNamespace(hidden_size=2))
    for name in ("action_in_proj", "action_out_proj", "action_time_mlp_in", "action_time_mlp_out", "state_proj"):
        setattr(model, name, nn.Linear(4, 4))
    model.sample_noise = lambda shape, device: torch.randn(shape)
    policy.model, policy.config = model, SimpleNamespace(action_feature=SimpleNamespace(shape=(3,)), device="cpu", chunk_size=5, max_action_dim=4, image_features=["a"])
    return SimpleNamespace(policy=policy, execution_horizon=2, context=lambda o: (model.state_proj(o), None, None), flow=lambda c, x: nn.Sequential(model.vlm_with_expert.lm_expert, model.action_in_proj, model.action_out_proj, model.action_time_mlp_in, model.action_time_mlp_out)(x) + c[0], postprocess=lambda x: 2 * x)

def test_stored_step_replays_its_logp_and_gradients_reach_only_the_trainable_parts():
    agent, observation = GaussianFlow(fake_vla()), torch.randn(4)
    actions, step = agent.act(observation)
    logp, values = agent.evaluate(observation, step["noise"], step["sample"])
    mean = agent.vla.flow(agent.vla.context(observation), step["noise"])[0, :2, :3]
    expected = (-0.5 * ((step["sample"] - mean) / agent.log_std.exp()) ** 2 - agent.log_std - 0.5 * np.log(2 * np.pi)).sum()
    assert actions.shape == (2, 3) and torch.allclose(torch.as_tensor(actions), (2 * step["sample"]).clamp(-1, 1))
    assert torch.allclose(logp, step["logp"]) and torch.allclose(logp, expected) and torch.allclose(values["cost"], step["cost"])
    (logp + values["reward"]).backward()
    model = agent.vla.policy.model
    assert {p for p in model.parameters() if p.requires_grad} == set(model.parameters()) - set(model.state_proj.parameters())
    assert all(p.grad is not None for p in [*agent.actor.parameters(), agent.log_std, *agent.critics["reward"].parameters()]) and all(p.grad is None for p in agent.critics["cost"].parameters())
