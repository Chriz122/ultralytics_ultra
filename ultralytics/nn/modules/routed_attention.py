"""Routed attention and window transformer blocks for YOLO-Master's C2f neck."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .block import C2f
from .conv import Conv


class RoutedAttention(nn.Module):
    """Mix attention heads using per-image weights, with optional local windows."""

    def __init__(self, channels, heads, experts, ratio, temperature, window=0, top_k=0, dropout=0., shortcut=True):
        super().__init__()
        self.heads = heads
        self.window = window
        self.temperature = temperature
        self.top_k = top_k
        self.shortcut = shortcut
        self.qkv = Conv(channels, channels * 3, 1, act=False)
        self.proj = Conv(channels, channels, 1, act=False)
        self.router = nn.Linear(channels, experts)
        self.head_weights = nn.Linear(experts, heads, bias=False)
        self.position = Conv(channels, channels, 3, g=channels, act=False)
        hidden = int(channels * ratio)
        self.ffn = nn.Sequential(Conv(channels, hidden, 1), nn.Dropout(dropout), Conv(hidden, channels, 1, act=False))

    def forward(self, x):
        b, c, h, w = x.shape
        logits = self.router(x.mean((2, 3))) / self.temperature
        # Normalize before top-k so even a single selected route receives gradients.
        routes = logits.softmax(-1)
        if self.top_k:
            scores, indices = routes.topk(self.top_k)
            routes = torch.zeros_like(routes).scatter(1, indices, scores)
        gate = self.head_weights(routes).sigmoid()
        qkv = self.qkv(x)
        wh, ww = (self.window, self.window) if self.window else (h, w)
        ph, pw = -h % wh, -w % ww
        rows, cols = (h + ph) // wh, (w + pw) // ww
        qkv = F.pad(qkv, (0, pw, 0, ph)).reshape(b, 3, self.heads, c // self.heads, rows, wh, cols, ww)
        qkv = qkv.permute(1, 0, 4, 6, 2, 5, 7, 3).reshape(3, b * rows * cols, self.heads, wh * ww, -1)
        features = F.scaled_dot_product_attention(*qkv.unbind(0))
        features = features.view(b, rows, cols, self.heads, wh, ww, -1)
        features = features * gate[:, None, None, :, None, None, None]
        features = features.permute(0, 3, 6, 1, 4, 2, 5).reshape(b, c, h + ph, w + pw)
        y = self.proj(features[:, :, :h, :w] + self.position(x))
        if self.shortcut:
            y = x + y
        return y + self.ffn(y)


class C2fMoA(C2f):
    """C2f with a learned mixture of attention heads."""

    def __init__(self, c1, c2, n, heads, experts, ratio, temperature, shortcut):
        super().__init__(c1, c2, n)
        self.m = nn.ModuleList(
            RoutedAttention(self.c, heads, experts, ratio, temperature, shortcut=shortcut) for _ in range(n)
        )


class C2fMoT(C2f):
    """C2f with top-k routing and local transformer windows."""

    def __init__(self, c1, c2, n, heads, experts, top_k, window, groups, ratio, temperature, dropout, expansion):
        super().__init__(c1, c2, n, e=expansion)
        self.m = nn.ModuleList(
            RoutedAttention(self.c, heads * groups, experts, ratio, temperature, window, top_k, dropout)
            for _ in range(n)
        )
