import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel

PATCHES = 256 # the image of size 224 x 224 is divided in patches of 14 x 14 resulting in (224 / 14)**2 = 256 patches
EMBED = 384

def default_device():
    return torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")

class Encoder(nn.Module):
    def __init__(self, dino_model="facebook/dinov2-with-registers-small", image_size=224):
        super().__init__()

        self.image_size = image_size
        self.dino = AutoModel.from_pretrained(dino_model).eval().requires_grad_(False)
        self.skip = 1 + self.dino.config.num_register_tokens
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    @torch.no_grad()
    def forward(self, images):
        x = images.flip(1).permute(0, 3, 1, 2).float() / 255
        x = F.interpolate(x, size=self.image_size, mode="bilinear", antialias=True)
        return self.dino(pixel_values=(x - self.mean) / self.std).last_hidden_state[:, self.skip:]

class Attention(nn.Module):
    def __init__(self, dim, heads, dim_head, dropout):
        super().__init__()
        self.heads, self.dropout = heads, dropout
        self.norm = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * heads * dim_head, bias=False)
        self.out = nn.Sequential(nn.Linear(heads * dim_head, dim), nn.Dropout(dropout))

    def forward(self, x, mask):
        q, k, v = self.qkv(self.norm(x)).unflatten(-1, (3, self.heads, -1)).permute(2, 0, 3, 1, 4)
        x = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=self.dropout if self.training else 0.0)
        return self.out(x.transpose(1, 2).flatten(2))

def feed_forward(dim, hidden, dropout):
    return nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, dim), nn.Dropout(dropout))

def embedding(inputs, dim, dropout):
    return nn.Sequential(nn.Linear(inputs, 128), nn.LayerNorm(128), nn.ReLU(), nn.Dropout(dropout), nn.Linear(128, dim), nn.LayerNorm(dim))

def head(dim, outputs):
    return nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, outputs))

class WorldModel(nn.Module):
    def __init__(self, state_dim, action_dim, embed=10, depth=6, heads=16, dim_head=64, mlp=2048, dropout=0.1, history=3):
        super().__init__()
        dim = 2 * EMBED + 2 * embed # 2 for the images and 2 for state and action
        self.state_encoder = embedding(state_dim, embed, dropout)
        self.action_encoder = embedding(action_dim, embed, dropout)
        self.position = nn.Parameter(torch.randn(1, 1, PATCHES, dim) * 0.02)
        self.time = nn.Parameter(torch.randn(1, history, 1, dim) * 0.02)
        self.layers = nn.ModuleList(
            nn.ModuleList([Attention(dim, heads, dim_head, dropout), feed_forward(dim, mlp, dropout)]) for _ in range(depth)
        )
        self.norm = nn.LayerNorm(dim)
        self.front_head = head(dim, EMBED)
        self.wrist_head = head(dim, EMBED)
        self.state_head = head(dim, state_dim)

    def forward(self, front, wrist, state, action):
        frames = front.shape[1]
        broadcast = lambda x: x[:, :, None].expand(-1, -1, PATCHES, -1)
        tokens = torch.cat([front, wrist, broadcast(self.state_encoder(state)), broadcast(self.action_encoder(action))], -1)
        x = (tokens + self.position + self.time[:, :frames]).flatten(1, 2)
        frame = torch.arange(frames, device=x.device).repeat_interleave(PATCHES)
        mask = frame[:, None] >= frame[None]
        for attention, mlp in self.layers:
            x = x + attention(x, mask)
            x = x + mlp(x)
        x = self.norm(x).unflatten(1, (frames, PATCHES))
        return self.front_head(x), self.wrist_head(x), self.state_head(x.mean(2))
