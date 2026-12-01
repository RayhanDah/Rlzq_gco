"""Réseaux à attention croisée sur l'obs v2 à jetons (ADR-016 D2), un seul réseau pour 1v1, 2v2 et 3v3.

`forward(obs (B, 265))` : encodeur « soi » (80 → W → W), encodeur de jeton partagé (37 → W → W), une attention croisée à
`heads` têtes (requête = soi ; clés, valeurs = jetons présents), puis tête MLP sur concat(soi, attention) (2W → W → W →
sortie). Invariant par permutation des jetons ; un jeton absent n'a aucun effet (poids d'attention nul). Une obs a
toujours au moins un adversaire présent, donc le softmax n'est jamais vide.

Initialisation (`models.policy`) : orthogonale, gain √2 sur les couches cachées ; tête de π gain 0,01, de V gain 1 ;
projections d'attention gain 1, biais nuls.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from models.policy import HIDDEN_GAIN, N_ACTIONS, POLICY_HEAD_GAIN, build_mlp, init_linear
from models.value import VALUE_HEAD_GAIN
from obs.tokens import SELF_DIM, TOKEN_DIM, TOKEN_OBS_DIM, split_tokens

WIDTH = 256
HEADS = 4


def _encoder(n_in: int, width: int) -> nn.Sequential:
    """MLP n_in → width → width, ReLU après chaque couche."""
    a, b = nn.Linear(n_in, width), nn.Linear(width, width)
    init_linear(a, HIDDEN_GAIN)
    init_linear(b, HIDDEN_GAIN)
    return nn.Sequential(a, nn.ReLU(), b, nn.ReLU())


class AttentionNet(nn.Module):
    """Tronc commun : `features(obs) -> (B, 2W)`, puis `head` (2W → W → W → n_out). `tok_width` : largeur de
    l'encodeur de jetons (défaut W) ; les clés et valeurs sont projetées de `tok_width` vers W."""

    def __init__(
        self, n_out: int, head_gain: float, width: int = WIDTH, heads: int = HEADS, tok_width: int | None = None
    ) -> None:
        super().__init__()
        if width % heads:
            raise ValueError(f"width={width} non divisible par heads={heads}")
        tw = width if tok_width is None else tok_width
        if tw < 1:
            raise ValueError(f"tok_width={tw} >= 1 attendu")
        self.obs_dim = TOKEN_OBS_DIM
        self.width, self.heads, self.tok_width = width, heads, tw
        self.self_enc = _encoder(SELF_DIM, width)
        self.tok_enc = _encoder(TOKEN_DIM, tw)
        self.q = nn.Linear(width, width)
        self.kv = nn.Linear(tw, 2 * width)
        self.o = nn.Linear(width, width)
        for lin in (self.q, self.kv, self.o):
            init_linear(lin, 1.0)
        self.head = build_mlp(2 * width, (width, width), n_out, head_gain)

    def features(self, obs: torch.Tensor) -> torch.Tensor:
        me, tok, present = split_tokens(obs)
        b, n = tok.shape[0], tok.shape[1]
        h, d = self.heads, self.width // self.heads
        s = self.self_enc(me)  # (B, W)
        t = self.tok_enc(tok)  # (B, N, W)
        q = self.q(s).view(b, h, 1, d)
        k, v = self.kv(t).view(b, n, 2, h, d).permute(2, 0, 3, 1, 4)  # chacun (B, H, N, d)
        score = (q @ k.transpose(-1, -2)).squeeze(-2) / math.sqrt(d)  # (B, H, N)
        score = score.float().masked_fill(~present[:, None, :], float("-inf"))
        attn = torch.softmax(score, -1).to(v.dtype)
        ctx = (attn.unsqueeze(-2) @ v).reshape(b, self.width)  # (B, W)
        return torch.cat([s, self.o(ctx)], -1)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.head(self.features(obs))
        return out


class AttentionPolicy(AttentionNet):
    """π(a | s) : `forward(obs (B, 265)) -> logits (B, 90)`."""

    def __init__(
        self, n_actions: int = N_ACTIONS, width: int = WIDTH, heads: int = HEADS, tok_width: int | None = None
    ) -> None:
        super().__init__(n_actions, POLICY_HEAD_GAIN, width, heads, tok_width)
        self.n_actions = n_actions


class AttentionValue(AttentionNet):
    """V(s) : `forward(obs (B, 265)) -> (B,)`."""

    def __init__(self, width: int = WIDTH, heads: int = HEADS, tok_width: int | None = None) -> None:
        super().__init__(1, VALUE_HEAD_GAIN, width, heads, tok_width)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return super().forward(obs).squeeze(-1)
