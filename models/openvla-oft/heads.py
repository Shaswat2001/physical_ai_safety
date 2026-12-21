import torch.nn as nn

class Block(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.ffn = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.ReLU())

    def forward(self, x):
        return x + self.ffn(x)

class MLPResNet(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.layer_norm1 = nn.LayerNorm(input_dim)
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.mlp_resnet_blocks = nn.ModuleList([Block(hidden_dim), Block(hidden_dim)])
        self.layer_norm2 = nn.LayerNorm(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        x = self.fc1(self.layer_norm1(x)).relu()
        for block in self.mlp_resnet_blocks:
            x = block(x)
        return self.fc2(self.layer_norm2(x))

class L1RegressionActionHead(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.model = MLPResNet(dim * 7, dim, 7)

    def forward(self, hidden):
        return self.model(hidden.reshape(hidden.shape[0], 8, -1))

    def predict_action(self, hidden):
        return self(hidden)

class ProprioProjector(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.fc1 = nn.Linear(8, dim)
        self.act_fn1 = nn.GELU()
        self.fc2 = nn.Linear(dim, dim)

    def forward(self, proprio):
        return self.fc2(self.act_fn1(self.fc1(proprio)))
