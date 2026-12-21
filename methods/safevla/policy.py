import numpy as np
import torch
from torch import nn

def expert(model):
    return [model.vlm_with_expert.lm_expert, model.action_in_proj, model.action_out_proj, model.action_time_mlp_in, model.action_time_mlp_out]

class GaussianFlow(nn.Module):
    def __init__(self, vla, log_std=-2.0, hidden=256):
        super().__init__()
        self.vla = vla
        config = vla.policy.config
        self.width, self.horizon = config.action_feature.shape[0], vla.execution_horizon
        vla.policy.requires_grad_(False)
        self.actor = nn.ModuleList(expert(vla.policy.model)).requires_grad_(True)
        self.log_std = nn.Parameter(torch.full((self.width,), float(log_std), device=config.device))
        features = vla.policy.model.vlm_with_expert.config.text_config.hidden_size * (len(config.image_features) + 1)
        self.critics = nn.ModuleDict({name: nn.Sequential(nn.Linear(features, hidden), nn.Tanh(), nn.Linear(hidden, 1)) for name in ("reward", "cost")}).to(config.device)

    def distribution(self, observation, noise):
        with torch.autocast(torch.device(self.vla.policy.config.device).type, enabled=False):
            with torch.no_grad():
                context = self.vla.context(observation)
            mean = self.vla.flow(context, noise)[0, : self.horizon, : self.width]
        return torch.distributions.Normal(mean, self.log_std.exp()), context[0]

    def values(self, features):
        return {name: critic(features).squeeze(-1) for name, critic in self.critics.items()}

    def evaluate(self, observation, noise, sample):
        distribution, features = self.distribution(observation, noise)
        return distribution.log_prob(sample).sum(), self.values(features)

    def act(self, observation, sample=True):
        config = self.vla.policy.config
        noise = self.vla.policy.model.sample_noise((1, config.chunk_size, config.max_action_dim), config.device)
        with torch.no_grad():
            distribution, features = self.distribution(observation, noise)
            sample = distribution.sample() if sample else distribution.mean
            step = {"noise": noise, "sample": sample, "logp": distribution.log_prob(sample).sum(), **self.values(features)}
        return np.clip(self.vla.postprocess(sample[None])[0].cpu().numpy(), -1.0, 1.0), step
