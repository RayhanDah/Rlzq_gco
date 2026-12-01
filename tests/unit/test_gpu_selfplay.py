"""Self-play à voies (ADR-016 D4) sur CPU : partition, logits gelés, bilans, rafraîchissement et reprise."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from training.gpu_selfplay import LaneSelfPlay, mode_specs  # noqa: E402

CPU = torch.device("cpu")


def _const_net(v: float) -> torch.nn.Module:
    net = torch.nn.Linear(3, 4)
    with torch.no_grad():
        net.weight.zero_()
        net.bias.fill_(v)
    return net


def _sp(**kw: object) -> LaneSelfPlay:
    modes = mode_specs([(10, 2), (5, 6)])  # 1v1 × 10 arènes, 3v3 × 5 arènes
    base: dict = {"past_fraction": 0.2, "n_lanes": 2, "snapshot_every": 1, "refresh_every": 1, "seed": 0}
    return LaneSelfPlay(modes, lambda: torch.nn.Linear(3, 4), CPU, **(base | kw))


def test_partition_freezes_one_side_of_past_arenas_per_mode() -> None:
    sp = _sp()
    # 1v1 : 2 arènes « passé » (0 et 5), 1 agent gelé chacune ; 3v3 : 1 arène (globale 10), 3 agents gelés.
    assert sp.past_arenas.tolist() == [0, 5, 10]
    assert sp.frozen_rows.tolist() == [0, 11, 20, 21, 22]  # arène 5 : camp orange gelé (slot 1)
    assert sp.learn_mask.sum() == 20 + 30 - 5
    assert sp.win_goal.tolist() == [-1, 1, -1]


def test_override_uses_each_arena_lane_and_leaves_learners() -> None:
    sp = _sp()
    sp.add_snapshot(_const_net(0.0), 0)
    sp.lanes[1].load_state_dict(_const_net(7.0).state_dict())
    sp.lane_of = torch.tensor([0, 1, 1])
    logits = torch.full((50, 4), -3.0)
    # Act
    out = sp.override_logits(torch.randn(50, 3), logits)
    # Assert
    assert out[0].tolist() == [0.0] * 4 and out[11].tolist() == [7.0] * 4 and out[20:23].eq(7.0).all()
    keep = torch.ones(50, dtype=torch.bool)
    keep[sp.frozen_rows] = False
    assert out[keep].eq(-3.0).all()


def test_results_update_quality_once_per_iteration() -> None:
    sp = _sp(refresh_every=1000, snapshot_every=1000)
    uid = sp.add_snapshot(_const_net(0.0), 0)
    sp.add_snapshot(_const_net(1.0), 0)  # deuxième membre : p < 1, donc q baisse vraiment
    done = torch.zeros(15, dtype=torch.bool)
    done[[0, 5, 10]] = True
    goal = torch.zeros(15, dtype=torch.long)
    goal[0] = -1  # gelé bleu, l'orange (politique courante) marque : victoire
    goal[5] = -1  # gelé orange, but dans le filet bleu : défaite
    q0 = sp.pool.q[uid]
    # Act
    sp.after_step(done, goal)
    stats = sp.end_iteration(0, _const_net(0.0))
    # Assert : arène 10 finie sans but (nul) ; une victoire contre l'instantané de la voie (uid 0 partout).
    assert sp.totals == {"wins": 1, "draws": 1, "losses": 1}
    assert stats["sp_win_rate"] == pytest.approx(1 / 3) and stats["sp_episodes"] == 3
    assert sp.pool.q[uid] < q0


def test_refresh_truncates_lane_arenas_then_loads_after_that_step() -> None:
    sp = _sp(snapshot_every=1, refresh_every=1, max_size=1)  # pool d'un seul membre : le tirage est le dernier
    sp.add_snapshot(_const_net(0.0), 0)
    sp.lane_of = torch.tensor([0, 1, 0])
    # Act 1 : fin d'itération -> nouvel instantané (uid 1) ; voie 0 rafraîchie, en attente.
    sp.end_iteration(0, _const_net(5.0))
    force = sp.force_trunc()
    # Assert 1 : arènes de la voie 0 (globales 0 et 10) tronquées ; poids encore anciens pour ce step.
    assert force is not None and force.nonzero().squeeze(1).tolist() == [0, 10]
    assert sp.force_trunc() is None
    assert sp.lanes[0].bias.eq(0.0).all() and sp.lane_uid[0] == 0
    # Act 2 : le step tronqué est joué ; les poids sont chargés après.
    done = torch.zeros(15, dtype=torch.bool)
    done[[0, 10]] = True
    sp.after_step(done, torch.zeros(15, dtype=torch.long))
    assert sp.lanes[0].bias.eq(5.0).all() and sp.lane_uid[0] == 1
    assert 0 not in sp.pool.q and 0 in sp.weights  # évincé du pool mais encore résident sur la voie 1


def test_state_dict_round_trip_is_exact() -> None:
    sp = _sp(snapshot_every=1, refresh_every=2)
    sp.add_snapshot(_const_net(0.0), 0)
    for it in range(3):
        sp.after_step(torch.rand(15) < 0.5, torch.randint(-1, 2, (15,)))
        sp.end_iteration(it, _const_net(float(it)))
    state = sp.state_dict()
    other = _sp(snapshot_every=1, refresh_every=2)
    # Act
    other.load_state_dict(state)
    # Assert : mêmes tirages ensuite, mêmes poids résidents, même pool.
    assert other.lane_uid == sp.lane_uid and other.pool.state_dict()["q"] == sp.pool.state_dict()["q"]
    for a, b in zip(other.lanes, sp.lanes, strict=True):
        assert torch.equal(a.bias, b.bias)
    d, g = torch.ones(15, dtype=torch.bool), torch.zeros(15, dtype=torch.long)
    sp.after_step(d, g)
    other.after_step(d, g)
    assert torch.equal(sp.lane_of, other.lane_of)


def test_forced_step_is_not_a_draw_and_its_win_goes_to_old_snapshot() -> None:
    sp = _sp(snapshot_every=1, refresh_every=1, max_size=1)
    old = sp.add_snapshot(_const_net(0.0), 0)
    sp.lane_of = torch.tensor([0, 0, 0])
    sp.end_iteration(0, _const_net(5.0))  # voie 0 -> nouvel instantané, en attente ; arènes 0, 5, 10 forcées
    sp.add_snapshot(_const_net(1.0), 0)  # garde `old` hors du pool ? non : max_size=1, `old` déjà évincé
    sp.force_trunc()
    done = torch.zeros(15, dtype=torch.bool)
    done[[0, 5, 10]] = True
    goal = torch.zeros(15, dtype=torch.long)
    goal[0] = -1  # arène 0 : la politique courante marque pendant le step forcé (victoire contre l'ancien)
    # Act
    sp.after_step(done, goal)
    stats = sp.end_iteration(1, _const_net(2.0))
    # Assert : une seule fin comptée (la victoire) ; les deux coupures sans but ne sont ni nuls ni défaites.
    assert stats["sp_episodes"] == 1 and stats["sp_win_rate"] == 1.0 and stats["sp_draw_rate"] == 0.0
    assert sp.totals["wins"] == 1 and sp.totals["draws"] == 0 and old not in sp.pool.q


def test_restart_episodes_applies_pending_refresh_and_clears_force() -> None:
    sp = _sp(snapshot_every=1, refresh_every=1, max_size=1)
    sp.add_snapshot(_const_net(0.0), 0)
    sp.end_iteration(0, _const_net(5.0))
    assert sp._pending is not None and sp._force is not None
    # Act
    sp.restart_episodes()
    # Assert
    assert sp._pending is None and sp.force_trunc() is None and sp.lanes[0].bias.eq(5.0).all()
