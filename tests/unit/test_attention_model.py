"""Réseaux à attention (ADR-016 D2) : formes, invariance par permutation des jetons, jetons absents sans effet."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from _helpers import assert_close  # noqa: E402

from models.attention import AttentionPolicy, AttentionValue  # noqa: E402
from obs.tokens import MAX_OTHERS, SELF_DIM, TOK_PRESENT, TOKEN_DIM, TOKEN_OBS_DIM  # noqa: E402


def _obs(b: int, n_present: int, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    obs = torch.randn(b, TOKEN_OBS_DIM, generator=g)
    tok = obs[:, SELF_DIM:].view(b, MAX_OTHERS, TOKEN_DIM)
    tok[:, n_present:] = 0.0
    tok[:, :n_present, TOK_PRESENT] = 1.0
    return obs


def test_shapes_and_near_uniform_initial_policy() -> None:
    torch.manual_seed(0)
    pi, v = AttentionPolicy(), AttentionValue()
    obs = _obs(64, 3)
    logits = pi(obs)
    assert logits.shape == (64, 90) and v(obs).shape == (64,)
    # gain 0,01 sur la tête : logits proches de 0, donc π initiale quasi uniforme (entropie ≈ ln 90).
    ent = -(torch.softmax(logits, -1) * torch.log_softmax(logits, -1)).sum(-1)
    assert (ent > 0.999 * torch.log(torch.tensor(90.0))).all()


@pytest.mark.parametrize("n_present", [1, 3, 5])
def test_permutation_of_present_tokens_is_invariant(n_present: int) -> None:
    torch.manual_seed(1)
    pi = AttentionPolicy()
    obs = _obs(32, n_present, seed=n_present)
    perm = torch.randperm(n_present)
    obs_p = obs.clone()
    tok_p = obs_p[:, SELF_DIM:].view(32, MAX_OTHERS, TOKEN_DIM)
    tok = obs[:, SELF_DIM:].view(32, MAX_OTHERS, TOKEN_DIM)
    tok_p[:, :n_present] = tok[:, perm]
    with torch.no_grad():
        assert_close(pi(obs_p), pi(obs), rtol=0, atol=1e-6)  # ordre des sommes : quelques ulp


def test_absent_token_content_has_no_effect() -> None:
    torch.manual_seed(2)
    v = AttentionValue()
    obs = _obs(16, 1)
    noisy = obs.clone()
    tok = noisy[:, SELF_DIM:].view(16, MAX_OTHERS, TOKEN_DIM)
    tok[:, 1:] = torch.randn(16, MAX_OTHERS - 1, TOKEN_DIM) * 100
    tok[:, 1:, TOK_PRESENT] = 0.0
    with torch.no_grad():
        assert torch.equal(v(noisy), v(obs))  # poids d'attention exactement nuls


def test_present_token_content_matters_and_gradients_flow() -> None:
    torch.manual_seed(3)
    pi = AttentionPolicy()
    obs = _obs(8, 2)
    other = obs.clone()
    other[:, SELF_DIM : SELF_DIM + 10] += 1.0  # premier jeton, présent
    assert not torch.allclose(pi(obs), pi(other))
    pi(obs).sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in pi.parameters())


def test_rejects_width_not_divisible_by_heads() -> None:
    with pytest.raises(ValueError):
        AttentionPolicy(width=250, heads=4)


def test_narrow_token_encoder_keeps_shapes_and_permutation_invariance() -> None:
    torch.manual_seed(4)
    pi, v = AttentionPolicy(width=64, tok_width=16), AttentionValue(width=32, tok_width=16)
    obs = _obs(8, 3)
    assert pi.tok_enc[0].out_features == 16 and pi.kv.in_features == 16 and pi(obs).shape == (8, 90)
    assert v(obs).shape == (8,)
    perm = obs.clone()
    t = perm[:, SELF_DIM:].view(8, MAX_OTHERS, TOKEN_DIM)
    t[:, :3] = obs[:, SELF_DIM:].view(8, MAX_OTHERS, TOKEN_DIM)[:, [2, 0, 1]]
    with torch.no_grad():
        assert_close(pi(perm), pi(obs), rtol=0, atol=1e-6)
