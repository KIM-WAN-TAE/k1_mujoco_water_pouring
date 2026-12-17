"""Shared Gaussian residual MLP, value/BC heads, and final joint/load history input."""
import os
import sys
sys.path.append(os.environ.get('HX4_TORCH_PATH', str(__import__('pathlib').Path(__file__).resolve().parents[2] / 'environment/site-packages')))
import torch
from vision_joint_load import STATIC, WIDTH
nn = torch.nn

class BaseActor(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.Sequential(nn.Linear(196,64),nn.Tanh(),nn.Linear(64,32),nn.Tanh())
        self.bc=nn.Linear(32,38)
        self.mean=nn.Linear(32,6)
        self.critic=nn.Linear(32,1)
        nn.init.zeros_(self.mean.weight);nn.init.zeros_(self.mean.bias)
        self.register_buffer('center',torch.zeros(196))
        self.register_buffer('scale',torch.ones(196))
    def forward(self,x):
        z=self.encoder(((x-self.center)/self.scale).clamp(-5,5))
        return self.mean(z).tanh(),self.critic(z).squeeze(-1),self.bc(z)

class Actor(BaseActor):
    def __init__(self):
        super().__init__()
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            layer = torch.nn.Linear(WIDTH, 64)
            layer.weight.zero_()
            layer.weight[:, :STATIC].copy_(self.encoder[0].weight)
            layer.bias.copy_(self.encoder[0].bias)
            self.encoder[0] = layer
        self.center = torch.zeros(WIDTH)
        self.scale = torch.ones(WIDTH)
