from types import SimpleNamespace

import numpy as np
import pytest

from highway_rl.config import ENV_CONFIG, SEED_SPLITS, apply_overrides
from highway_rl.environment import (
    BLOCKED_FLAG,
    LEFT_MARGIN,
    N_FEATURES,
    RIGHT_MARGIN,
    decision_features,
    make_env,
)
from highway_rl.evaluate import MarginPriorityPolicy, _EpisodeAccumulator
from highway_rl.study import REWARDS, SEEDS, evaluation_settings, paired_intervals
from highway_rl.train import _make_vector_env


@pytest.fixture
def env():
    config = dict(
        ENV_CONFIG,
        decision_features=True,
        check_pass_window=True,
        shield_rear_ttc=3.0,
        prepare_speed=30.0,
        overtake_reward=0.0,
        pass_success_reward=6.0,
        pass_expired_penalty=-3.0,
        open_road_change_penalty=-2.0,
    )
    wrapped = make_env(config=config, seed=42)
    try:
        yield wrapped
    finally:
        wrapped.close()


def test_success_counter_ignores_reward_sign(env):
    totals = _EpisodeAccumulator(0, 40)
    for outcome, bonus in [("success", 0), ("expired", -3), (None, 99)]:
        totals.record_transition(
            env, 0.0, {"overtake_outcome": outcome, "overtake_bonus": bonus}
        )
    assert totals.to_metrics(0, env).overtakes == 1


@pytest.mark.parametrize(
    "clearance,expected", [(6.0, (6.0, "success")), (5.0, (-3.0, "expired"))]
)
def test_flat_outcome_only_once_with_strict_margin(env, clearance, expected):
    road = env.unwrapped
    leader = next(other for other in road.road.vehicles if other is not road.vehicle)
    leader.position[0] = road.vehicle.position[0] - clearance
    road._overtake_leader = leader
    road._overtake_blocked = 0.25
    road._overtake_source_lane = 0
    road._overtake_countdown = 1
    assert road._resolve_overtake(1, terminated=False, truncated=False) == expected
    assert road._resolve_overtake(1, terminated=False, truncated=False) == (0.0, None)


def test_traffic_features_leave_action_mask_unchanged(env):
    obs, _ = env.reset(seed=1)
    assert obs.shape == (N_FEATURES + 3,) == env.observation_space.shape
    assert np.isfinite(obs).all() and np.max(np.abs(obs)) <= 1
    assert obs.dtype == np.float32
    np.testing.assert_array_equal(obs[-3:], env.action_masks())
    assert ENV_CONFIG["decision_features"] is False
    assert ENV_CONFIG["pass_success_reward"] == 0.0
    for _ in range(4):
        obs, *_ = env.step(1)
        np.testing.assert_array_equal(obs[-3:], env.action_masks())
        np.testing.assert_allclose(obs[:-3], decision_features(env.unwrapped))


def test_unblocked_lane_change_and_keep_have_distinct_costs(env):
    road = env.unwrapped
    road.road.vehicles[:] = [road.vehicle]
    road._cache.clear()
    assert np.isfinite(decision_features(road)).all()
    allowed = next(i for i in (0, 2) if env.action_masks()[i])
    road._capture_decision_context(allowed)
    assert road._rewards(allowed)["open_road_change_penalty"] == 1
    road._capture_decision_context(1)
    assert road._rewards(1)["open_road_change_penalty"] == 0


def test_margin_rule_uses_only_available_lanes_and_holds_open_road():
    rule = MarginPriorityPolicy()
    obs = np.zeros(N_FEATURES + 3)
    obs[LEFT_MARGIN] = 0.9
    obs[RIGHT_MARGIN] = 0.2
    assert rule.predict(obs, action_masks=[1, 1, 1])[0] == 1
    obs[BLOCKED_FLAG] = 1
    assert rule.predict(obs, action_masks=[1, 1, 1])[0] == 0
    assert rule.predict(obs, action_masks=[0, 1, 1])[0] == 2
    assert rule.predict(obs, action_masks=[0, 1, 0])[0] == 1
    with pytest.raises(ValueError, match="decision_features"):
        rule.predict(np.zeros(53), action_masks=[1, 1, 1])


def test_configuration_validation_is_transactional():
    original = ENV_CONFIG.copy()
    for invalid in (
        ["pass_success_reward=-1"],
        ["pass_expired_penalty=1"],
        ["decision_features=true", "action_mask_observation=false"],
    ):
        with pytest.raises(ValueError):
            apply_overrides(invalid)
    assert ENV_CONFIG == original


def test_spawned_worker_receives_overrides(tmp_path, monkeypatch):
    monkeypatch.setitem(ENV_CONFIG, "decision_features", True)
    monkeypatch.setitem(ENV_CONFIG, "pass_success_reward", 6.0)
    args = SimpleNamespace(
        model_path=tmp_path / "model",
        log_dir=tmp_path / "log",
        vec_env="subproc",
        n_envs=1,
        seed=2,
    )
    vec = _make_vector_env(args)
    try:
        assert vec.reset().shape == (1, N_FEATURES + 3)
        assert vec.get_attr("config")[0]["pass_success_reward"] == 6.0
    finally:
        vec.close()


def test_study_splits_and_matched_comparators():
    used = set(SEEDS)
    for start, count in SEED_SPLITS.values():
        group = set(range(start, start + count))
        assert not group & used
        used.update(group)
    assert REWARDS["legacy"] == []
    assert (
        evaluation_settings("outcome_41")
        == evaluation_settings("legacy_41")
        == evaluation_settings("margin-priority")
    )


def test_paired_bootstrap_keeps_scenes_aligned_and_uses_ratio_of_totals():
    baseline = np.array([[[1, 1, 0], [1, 3, 1]]])
    candidate = np.repeat(baseline, 3, axis=0)
    np.testing.assert_array_equal(
        paired_intervals(candidate, baseline), np.zeros((4, 3))
    )
    candidate[:, 1, 0] = 2
    delta = paired_intervals(candidate, baseline)
    assert delta[0, 0] == pytest.approx(0.5)
    assert delta[2, 0] == pytest.approx(25.0)
    with pytest.raises(ValueError):
        paired_intervals(candidate, baseline[:, :1])


def test_report_rejects_misaligned_scenes_or_settings(tmp_path):
    import json

    from highway_rl.study import read_run

    d = tmp_path / "legacy_41_test"
    d.mkdir()
    meta = {
        "seed_start": 9000,
        "seed_split": "test",
        "episodes": 100,
        "config_overrides": {},
        "algorithm": "maskable-ppo",
        "overtake_accounting_balanced": True,
    }
    summary = d / "summary.json"
    summary.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match="Mismatched protocol"):
        read_run(tmp_path, "legacy_41", "test")
    meta["config_overrides"] = {
        "shield_rear_ttc": 3.0,
        "check_pass_window": True,
        "prepare_speed": 30.0,
        "decision_features": True,
    }
    summary.write_text(json.dumps(meta), encoding="utf-8")
    (d / "episodes.csv").write_text("episode\n1\n1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="misaligned episodes"):
        read_run(tmp_path, "legacy_41", "test")
