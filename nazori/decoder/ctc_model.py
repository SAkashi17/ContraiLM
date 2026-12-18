"""なぞりの推定モデル：畳み込み（時間を 1/2 に間引く）＋ Transformer エンコーダ ＋ CTC 出力。"""

from __future__ import annotations

import math

import torch
from torch import nn

from ctc_data import FEAT_DIM, N_CLASSES


class GestureCTC(nn.Module):
    def __init__(self, d: int = 128, layers: int = 4, heads: int = 4, ff: int = 256, dropout: float = 0.1):
        super().__init__()
        self.inp = nn.Linear(FEAT_DIM, d)
        self.conv = nn.Conv1d(d, d, kernel_size=5, stride=2, padding=2)
        layer = nn.TransformerEncoderLayer(d, heads, ff, dropout, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, N_CLASSES)
        self.d = d

    @staticmethod
    def out_lengths(lens: torch.Tensor) -> torch.Tensor:
        return (lens - 1) // 2 + 1

    def _pos(self, t: int, device) -> torch.Tensor:
        pos = torch.arange(t, device=device).unsqueeze(1)
        div = torch.exp(torch.arange(0, self.d, 2, device=device) * (-math.log(10000.0) / self.d))
        pe = torch.zeros(t, self.d, device=device)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        return pe

    def forward(self, x: torch.Tensor, lens: torch.Tensor):
        """x: (B, T, F) → log_probs (B, T', C), out_lens (B,)"""
        h = torch.relu(self.inp(x))
        h = self.conv(h.transpose(1, 2)).transpose(1, 2)
        olens = self.out_lengths(lens)
        t = h.shape[1]
        h = h + self._pos(t, h.device)
        mask = torch.arange(t, device=h.device)[None, :] >= olens.to(h.device)[:, None]
        h = self.enc(h, src_key_padding_mask=mask)
        return self.out(self.norm(h)).log_softmax(-1), olens
