from types import SimpleNamespace

import numpy as np
import pytest

from highway_rl.config import ENV_CONFIG, apply_overrides
from highway_rl.environment import make_env
from highway_rl.evaluate import MaskPriorityPolicy


@pytest.fixture
def road():
    env = make_env(seed=3)
    try:
        yield env.unwrapped
    finally:
        env.close()


def test_rear_ttc_uses_bumper_gap_and_closing_speed(road, monkeypatch):
    road.vehicle.speed = 25.0
    road.vehicle.heading = 0.0
    rear = SimpleNamespace(LENGTH=5.0, velocity=np.array([30.0, 0.0]))
    monkeypatch.setattr(
        road, "_lane_neighbours", lambda _: (None, float("inf"), rear, 18.0)
    )
    assert road._lane_change_safe(road.vehicle.lane_index)
    monkeypatch.setitem(road.config, "shield_rear_ttc", 3.0)
    assert not road._lane_change_safe(road.vehicle.lane_index)
    rear.velocity[0] = 24.0
    assert road._lane_change_safe(road.vehicle.lane_index)


def test_pass_horizon_accounts_for_frequency_and_remaining_time(road, monkeypatch):
    road.vehicle.speed = 25.0
    road.vehicle.heading = 0.0
    monkeypatch.setattr(road, "_leader", lambda: SimpleNamespace(velocity=[20.0, 0.0]))
    monkeypatch.setattr(road, "_blocked", lambda: 1.0)
    monkeypatch.setattr(road, "_front_gap", lambda: 35.0)
    assert road._pass_reachable()
    monkeypatch.setitem(road.config, "policy_frequency", 2)
    assert not road._pass_reachable()
    road.time = road.config["duration"] - 1
    monkeypatch.setitem(road.config, "policy_frequency", 1)
    assert not road._pass_reachable()
    monkeypatch.setattr(road, "_blocked", lambda: 0.0)
    assert road._pass_reachable()


def test_predictive_mask_and_execution_agree(road, monkeypatch):
    monkeypatch.setitem(road.config, "shield_rear_ttc", 3.0)
    monkeypatch.setitem(road.config, "check_pass_window", True)
    for _ in range(20):
        mask = road.action_mask()
        assert mask[1]
        for a in range(3):
            assert bool(mask[a]) == (road._shield(a) == a)
        _, _, done, timeout, _ = road.step(1)
        if done or timeout:
            break


def test_reject_invalid_predictive_settings():
    before = ENV_CONFIG.copy()
    with pytest.raises(ValueError):
        apply_overrides(["check_pass_window=true", "shield_rear_ttc=-1"])
    assert ENV_CONFIG == before


def test_priority_baseline_uses_only_available_actions():
    policy = MaskPriorityPolicy()
    for mask, expected in [([1, 1, 1], 2), ([1, 1, 0], 0), ([0, 1, 0], 1)]:
        assert policy.predict(None, action_masks=mask)[0] == expected
