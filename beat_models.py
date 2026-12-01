"""Compact beat models for the matched development comparison."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from train_cnn import BeatCNN, CLASSES, WIDTH

PATCH = 8
TOKENS = WIDTH // PATCH
HIDDEN = 16


def selective_scan(decay, update):
    """Evaluate h[t] = decay[t] * h[t-1] + update[t] from a zero state."""
    offset = 1
    while offset < update.shape[1]:
        next_update = update[:, offset:] + decay[:, offset:] * update[:, :-offset]
        next_decay = decay[:, offset:] * decay[:, :-offset]
        update = torch.cat((update[:, :offset], next_update), dim=1)
        decay = torch.cat((decay[:, :offset], next_decay), dim=1)
        offset *= 2
    return update


class SelectiveStateBlock(nn.Module):
    """Mamba-1-style selective state update using ordinary PyTorch operations."""

    def __init__(self, width=HIDDEN, state_size=4):
        super().__init__()
        inner = 2 * width
        self.state_size = state_size
        self.dt_rank = math.ceil(width / 16)
        self.input = nn.Linear(width, 2 * inner, bias=False)
        self.local = nn.Conv1d(inner, inner, kernel_size=4, padding=3, groups=inner)
        self.select = nn.Linear(inner, self.dt_rank + 2 * state_size, bias=False)
        self.step = nn.Linear(self.dt_rank, inner)
        self.log_rates = nn.Parameter(torch.arange(1, state_size + 1).float().log().repeat(inner, 1))
        self.skip = nn.Parameter(torch.ones(inner))
        self.output = nn.Linear(inner, width, bias=False)
        with torch.no_grad():
            nn.init.uniform_(self.step.weight, -self.dt_rank**-0.5, self.dt_rank**-0.5)
            step = torch.empty(inner).uniform_(math.log(0.001), math.log(0.1)).exp()
            self.step.bias.copy_(torch.log(torch.expm1(step)))

    def forward(self, tokens):
        signal, gate = self.input(tokens).chunk(2, dim=-1)
        n_tokens = tokens.size(1)
        signal = F.silu(self.local(signal.transpose(1, 2))[..., :n_tokens].transpose(1, 2))
        dt, drive, readout = self.select(signal).split(
            (self.dt_rank, self.state_size, self.state_size), dim=-1
        )
        step = F.softplus(self.step(dt))
        decay = torch.exp(-step.unsqueeze(-1) * self.log_rates.exp())
        update = (step * signal).unsqueeze(-1) * drive.unsqueeze(-2)
        state = selective_scan(decay, update)
        read = (state * readout.unsqueeze(-2)).sum(dim=-1) + self.skip * signal
        return self.output(read * F.silu(gate))


class BeatSequenceModel(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.frontend = None
        if kind == "cnn_mamba":
            self.frontend = nn.Sequential(*list(BeatCNN().features.children())[:-1], nn.AvgPool1d(2))
        input_width = 48 if self.frontend is not None else 2 * PATCH
        self.embed = nn.Linear(input_width, HIDDEN)
        self.position = None
        if kind == "transformer":
            self.position = nn.Parameter(torch.empty(1, TOKENS, HIDDEN))
            nn.init.normal_(self.position, std=0.02)
            self.sequence = nn.TransformerEncoderLayer(
                d_model=HIDDEN, nhead=4, dim_feedforward=32, dropout=0.0, batch_first=True
            )
        else:
            self.norm = nn.LayerNorm(HIDDEN)
            self.sequence = SelectiveStateBlock()
        self.head = nn.Linear(HIDDEN, len(CLASSES))

    def forward(self, wave):
        if self.frontend is None:
            tokens = wave.unfold(2, PATCH, PATCH).transpose(1, 2).flatten(2)
        else:
            tokens = self.frontend(wave).transpose(1, 2)
        z = self.embed(tokens)
        if self.position is None:
            encoded = z + self.sequence(self.norm(z))
        else:
            encoded = self.sequence(z + self.position)
        return self.head(encoded.mean(dim=1))


def build_model(kind):
    if kind == "cnn":
        return BeatCNN()
    if kind in ("mamba", "transformer", "cnn_mamba"):
        return BeatSequenceModel(kind)
    raise ValueError(f"Unknown beat model: {kind}")
