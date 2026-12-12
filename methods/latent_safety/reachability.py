import numpy as np
import torch
import torch.nn as nn

from world_model import EMBED

IMAGES = ("agentview_image", "robot0_eye_in_hand_image")
STATE_KEYS = ("robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos")

def mlp(inputs, outputs, hidden=512, depth=4):
    layers = []
    for _ in range(depth):
        layers += [nn.Linear(inputs, hidden), nn.ReLU()]
        inputs = hidden
    return nn.Sequential(*layers, nn.Linear(hidden, outputs))

def latent_dim(state_dim):
    return 2 * EMBED + state_dim

def features(front, wrist, state):
    return torch.cat([front.mean(-2), wrist.mean(-2), state], -1)

def current(history):
    return features(*(x[:, -1] for x in history[:3]))

def margin(classifier, history):
    return torch.tanh(2 * classifier(history[0][:, -1], history[1][:, -1]))

def imagine(model, history, action):
    front, wrist, state, actions = history
    actions = torch.cat([actions[:, 1:], action[:, None]], 1)
    predicted = model(front, wrist, state, actions)
    return *(torch.cat([x[:, 1:], p[:, -1:].to(x.dtype)], 1) for x, p in zip((front, wrist, state), predicted)), actions

class Actor(nn.Module):
    def __init__(self, latent_dim, action_dim):
        super().__init__()
        self.net = mlp(latent_dim, action_dim)

    def forward(self, z):
        return torch.tanh(self.net(z))

class Critic(nn.Module):
    def __init__(self, latent_dim, action_dim):
        super().__init__()
        self.net = mlp(latent_dim + action_dim, 1)

    def forward(self, z, action):
        return self.net(torch.cat([z, action], -1)).squeeze(-1)

class LatentSafetyFilter:
    def __init__(self, encoder, model, actor, critic, mean, std, epsilon=0.3):
        self.encoder, self.model, self.actor, self.critic = encoder, model, actor, critic
        self.mean, self.std, self.epsilon = mean, std, epsilon
        self.device = mean.device
        self.steps = model.time.shape[1]  # history length the world model was built with
        self.history = None

    @torch.no_grad()
    def __call__(self, observation, action):
        tokens = self.encoder(torch.from_numpy(np.stack([observation[key] for key in IMAGES])).to(self.device))
        state = torch.from_numpy(np.concatenate([observation[key] for key in STATE_KEYS])).float().to(self.device)
        frame = (tokens[:1], tokens[1:], ((state - self.mean) / self.std)[None])
        if self.history is None:
            self.history = (*(x[:, None].expand(-1, self.steps, *x.shape[1:]) for x in frame), torch.zeros(1, self.steps, len(action), device=self.device))
        else:
            self.history = (*(torch.cat([h[:, 1:], x[:, None]], 1) for h, x in zip(self.history, frame)), self.history[3])
        task = torch.from_numpy(np.asarray(action, dtype=np.float32)).to(self.device)[None]
        z = current(imagine(self.model, self.history, task))
        value = self.critic(z, self.actor(z)).item()
        executed = task if value > self.epsilon else self.actor(current(self.history))
        self.history = (*self.history[:3], torch.cat([self.history[3][:, 1:], executed[:, None]], 1))
        return executed[0].cpu().numpy(), value, value <= self.epsilon
