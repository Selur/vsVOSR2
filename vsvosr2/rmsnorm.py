"""RMS normalization over the last dimension, with a learned scale named `weight`.

The upstream DiT imports `RMSNorm` from `models/rmsnorm.py`, a file under another licence that this package does not
ship; `engine` registers this module under that name before the DiT is imported.
"""

from __future__ import annotations

import torch
from torch import nn


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # computed in float32, cast back to the input type, then scaled
        x32 = x.float()
        normed = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + self.eps)
        return normed.type_as(x) * self.weight
