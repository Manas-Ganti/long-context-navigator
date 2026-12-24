"""The pre-registered paired test."""

import pytest

from longctx.compare import compare


def trajs(correct):
    return [{"instance_id": f"i{k}", "correct": bool(c)} for k, c in enumerate(correct)]


def run(control, *seeds):
    return compare(trajs(control), [trajs(s) for s in seeds], resamples=4000)


control = [1] * 60 + [0] * 40


def test_clear_gain_meets_the_rule():
    better = [1] * 75 + [0] * 25
    rep = run(control, better, better, better)
    assert rep["difference"] == pytest.approx(0.15)
    assert rep["p_value"] < 0.01
    assert rep["ci95"][0] > 0
    assert rep["conditions_1_to_3_met"]


def test_no_change_does_not():
    rep = run(control, control, control, control)
    assert rep["p_value"] == 1.0
    assert not rep["conditions_1_to_3_met"]


def test_one_negative_seed_fails_the_rule():
    better, worse = [1] * 80 + [0] * 20, [1] * 58 + [0] * 42
    rep = run(control, better, better, worse)
    assert rep["difference"] > 0.05
    assert not rep["conditions_1_to_3_met"]


def test_needs_three_seeds():
    assert not run(control, [1] * 75 + [0] * 25)["conditions_1_to_3_met"]


def test_instances_must_match():
    with pytest.raises(ValueError):
        compare(trajs([1, 0]), [trajs([1])])
