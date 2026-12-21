from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from policy import GaussianFlow

def fake_vla(width=3, dim=4, chunk=5, horizon=2, hidden=6):
    model = nn.Module()
    model.vlm_with_expert = nn.Module()
    model.vlm_with_expert.config = SimpleNamespace(text_config=SimpleNamespace(hidden_size=hidden))
    for name, layer in {"lm_expert": nn.Linear(dim, dim), "action_in_proj": nn.Linear(dim, dim), "action_out_proj": nn.Linear(dim, dim), "action_time_mlp_in": nn.Linear(1, 1), "action_time_mlp_out": nn.Linear(1, 1), "state_proj": nn.Linear(dim, dim)}.items():
        setattr(model.vlm_with_expert if name == "lm_expert" else model, name, layer)
    model.sample_noise = lambda shape, device: torch.randn(shape)
    config = SimpleNamespace(action_feature=SimpleNamespace(shape=(width,)), device="cpu", chunk_size=chunk, max_action_dim=dim, image_features=["a"])
    policy = nn.Module()
    policy.model, policy.config = model, config
    flow = lambda context, x: model.action_out_proj(model.vlm_with_expert.lm_expert(model.action_in_proj(x))) * model.action_time_mlp_out(model.action_time_mlp_in(torch.ones(1))) + context[0][:dim]
    context = lambda observation: (model.state_proj(observation).repeat(3)[: 2 * hidden], None, None)
    return SimpleNamespace(policy=policy, execution_horizon=horizon, context=context, flow=flow, postprocess=lambda x: 2 * x)

def test_stored_step_replays_its_logp_and_gradients_reach_only_the_trainable_parts():
    agent = GaussianFlow(fake_vla())
    observation = torch.randn(4)
    actions, step = agent.act(observation)
    assert actions.shape == (2, 3) and torch.allclose(torch.as_tensor(actions), (2 * step["sample"]).clamp(-1, 1))
    logp, values = agent.evaluate(observation, step["noise"], step["sample"])
    mean = agent.vla.flow(agent.vla.context(observation), step["noise"])[0, :2, :3]
    expected = (-0.5 * ((step["sample"] - mean) / agent.log_std.exp()) ** 2 - agent.log_std - 0.5 * np.log(2 * np.pi)).sum()
    assert torch.allclose(logp, step["logp"]) and torch.allclose(logp, expected) and torch.allclose(values["cost"], step["cost"])
    logp.backward()
    model = agent.vla.policy.model
    assert agent.log_std.grad is not None and all(p.grad is not None for p in agent.actor.parameters())
    assert {p for p in model.parameters() if p.requires_grad} == set(agent.actor.parameters()) and all(p.grad is None for p in agent.critics.parameters())
    values["reward"].backward()
    assert all(p.grad is not None for p in agent.critics["reward"].parameters())
