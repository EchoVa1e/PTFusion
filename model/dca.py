import math

import torch
from torch import nn
from torch.nn import functional as F


class DCA(nn.Module):
    def __init__(self, dim, num_tokens):
        super().__init__()
        self.wq = nn.Linear(dim, dim)
        self.wk = nn.Linear(dim, dim)
        self.wv = nn.Linear(dim, dim)
        self.scale = nn.Parameter(torch.full((num_tokens,), 0.5))
        self.log_num_tokens = math.log(num_tokens)

    def forward(self, features, dictionary):
        q = F.normalize(self.wq(features), dim=-1)
        k = F.normalize(self.wk(dictionary), dim=-1)
        v = self.wv(dictionary)
        attention = q @ k.transpose(-2, -1)
        attention = attention * (1 + self.scale.clamp(0, 1) * self.log_num_tokens)
        attention = attention.softmax(dim=-1)
        return attention @ v, attention
