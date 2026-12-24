"""GRPO update-rule invariants. No model needed (the dropout test needs torch)."""

from types import SimpleNamespace

import pytest

from longctx.train_grpo import disable_dropout, group_advantages, make_samples


def traj(reward, n_steps):
    step = {"prompt_ids": [1], "completion_ids": [2]}
    return SimpleNamespace(reward=reward, steps=[dict(step) for _ in range(n_steps)])


def test_all_correct_group_keeps_small_advantages():
    # beta=0.05, min 6 steps: seven episodes take 6 steps, one takes 8
    rewards = [1 - 0.05] * 7 + [1 - 0.05 * 8 / 6]
    adv = group_advantages(rewards)
    assert max(abs(a) for a in adv) < 0.02
    assert adv[-1] < 0 < adv[0]
    assert sum(adv) == pytest.approx(0.0, abs=1e-12)


def test_correct_vs_wrong_outweighs_step_efficiency():
    efficiency = group_advantages([0.95] * 7 + [0.933])
    outcome = group_advantages([0.95] * 7 + [0.0])
    assert abs(outcome[-1]) > 20 * abs(efficiency[-1])


def test_identical_rewards_give_no_gradient():
    assert group_advantages([0.95] * 8) == [0.0] * 8
    samples, info = make_samples([traj(0.95, 3)] * 4, 1, 4)
    assert samples == []
    assert info["usable_groups"] == 0.0


def test_loss_divisor_is_constant_and_episodes_weigh_the_same():
    # one informative group, one with no signal: the divisor still counts both
    trajs = [traj(0.95, 2), traj(0.0, 10), traj(0.0, 3), traj(0.0, 3)]
    samples, info = make_samples(trajs, 2, 2)
    assert info["loss_divisor"] == 4
    assert info["usable_groups"] == 0.5
    assert sum(s["weight"] for s in samples if s["advantage"] > 0) == pytest.approx(1.0)
    assert sum(s["weight"] for s in samples if s["advantage"] < 0) == pytest.approx(1.0)


def test_disable_dropout():
    torch = pytest.importorskip("torch")
    model = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.Sequential(torch.nn.Dropout(0.05)))
    disable_dropout(model)
    assert model[1][0].p == 0.0
