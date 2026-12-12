"""Highway lane-change decision environment: PPO decides lateral, rules drive speed.

Scope
-----
The policy's action space is lateral only - keep lane, move left, move right.
Speed is produced by a fixed rule-based controller, so the degenerate
"press SLOWER forever" policy of earlier iterations is not expressible at all;
the safety problem it was covering for is handled below the policy instead.

Three layers, from the policy downwards:

1. **Safety shield** - vetoes lane changes into occupied lanes and blocks a
   second change while one is still settling (no weaving).
2. **Rule-based longitudinal controller** - cruises at 30 m/s, eases to 25 m/s
   while looking for a gap, matches and then backs off from a slow leader. Its
   commanded acceleration is clipped, because the stock ``ControlledVehicle``
   applies none and would otherwise brake far harder than the IDM traffic.
3. **Rewards** - safety, efficiency, and credit for *completed* overtakes, all
   keyed off one shared ``blocked`` signal so the terms cannot disagree.

Action availability is exposed in the observation: the shield rewrites actions,
and PPO must not keep crediting requests that were never executed.
"""

from __future__ import annotations

import gymnasium as gym
import highway_env  # noqa: F401 - importing registers highway-env environments
import numpy as np
from gymnasium import spaces
from highway_env import utils
from highway_env.envs.highway_env import HighwayEnvFast
from highway_env.vehicle.controller import ControlledVehicle

from highway_rl.config import ACTION_NAMES, ENV_CONFIG, ENV_ID, validate_env_config

INF = float("inf")
N_ACTIONS = len(ACTION_NAMES)

# Everything the reward needs from *before* the physics update. Populated at
# decision time so the reward never has to guess which side of the step a
# cached value came from.
# How an armed overtake attempt can resolve. Emitted on the single step where
# the attempt terminates, so a caller counting outcomes counts *attempts* and
# not steps. The invariant is
#     attempts == sum(outcomes) + superseded
# which evaluate.py asserts on. An attempt that is still armed simply reports
# nothing this step; it resolves later as one of the outcomes below, or is
# superseded by a newer manoeuvre.
OVERTAKE_OUTCOMES = (
    "success",  # cleared the leader by the required margin
    "expired",  # the window ran out
    "returned_to_source_lane",  # merged back before completing the pass
    "crashed",
    "lost_leader",  # the leader left the road mid-attempt
    "episode_ended",  # still armed when the episode was cut off
)

EMPTY_DECISION_CTX: dict[str, object] = {
    "blocked": 0.0,
    "can_escape": False,
    "lane_change_requested": False,
    "valid_lane_change": False,
    "cooldown_active": False,
    "shield_intervened": False,
}


class HighwayLaneChangeEnv(HighwayEnvFast):
    """HighwayEnvFast with a lateral-only action space and a rule-based speed layer."""

    def __init__(self, *args, **kwargs) -> None:
        # AbstractEnv.__init__ calls reset(), so these must exist before super().
        self._previous_lane = 0
        self._shield_intervened = False
        self._shield_mode = 0
        self._lane_change_cooldown = 0
        self._overtake_leader = None
        self._overtake_blocked = 0.0
        self._overtake_source_lane = 0
        self._overtake_countdown = 0
        self._cache: dict = {}
        self._decision_ctx: dict = dict(EMPTY_DECISION_CTX)
        super().__init__(*args, **kwargs)

    # ------------------------------------------------------------------
    # traffic context
    # ------------------------------------------------------------------

    def _leader(self):
        if "leader" in self._cache:
            return self._cache["leader"]
        front, _ = self.road.neighbour_vehicles(self.vehicle, self.vehicle.lane_index)
        self._cache["leader"] = front
        return front

    def _forward_speed(self) -> float:
        return float(self.vehicle.speed * np.cos(self.vehicle.heading))

    def _front_gap(self) -> float:
        leader = self._leader()
        if leader is None:
            return INF
        return max(float(self.vehicle.lane_distance_to(leader)), 0.0)

    @staticmethod
    def _ttc(gap: float, closing_speed: float) -> float:
        """Time to collision; infinite when the gap is not closing."""
        if gap == INF or closing_speed <= 0.1:
            return INF
        return gap / closing_speed

    def _congestion(self) -> float:
        """0 when the road ahead is open, ramps to 1 at zero time headway."""
        if "congestion" in self._cache:
            return self._cache["congestion"]
        gap = self._front_gap()
        if gap == INF:
            value = 0.0
        else:
            time_headway = gap / max(self._forward_speed(), 1.0)
            safe = float(self.config["safe_time_headway"])
            value = float(np.clip((safe - time_headway) / safe, 0.0, 1.0))
        self._cache["congestion"] = value
        return value

    def _blocked(self) -> float:
        """How strongly a slow leader is holding the ego up, in [0, 1].

        Measured as catch-up time at the desired speed rather than by comparing
        speeds against a fixed threshold: a leader 80 m ahead going 25 does not
        stop us from reaching 30, a leader 30 m ahead going 25 does.

        Boundaries: no leader -> 0; leader at or above the desired speed -> 0;
        a negligible closing speed -> 0 (treated as an infinite catch-up time).
        """
        if "blocked" in self._cache:
            return self._cache["blocked"]
        leader = self._leader()
        value = 0.0
        if leader is not None:
            closing = float(self.config["desired_speed"]) - float(leader.speed)
            gap = self._front_gap()
            if closing > 0.1 and gap != INF:
                horizon = float(self.config["block_horizon"])
                catch_time = gap / closing
                if catch_time < horizon:
                    value = float(np.clip(1.0 - catch_time / horizon, 0.0, 1.0))
        self._cache["blocked"] = value
        return value

    def _lane_neighbours(self, lane_index):
        """(front vehicle, front gap, rear vehicle, rear gap) on `lane_index`."""
        key = ("lane", lane_index)
        if key in self._cache:
            return self._cache[key]
        lane = self.road.network.get_lane(lane_index)
        s_self = lane.local_coordinates(self.vehicle.position)[0]
        # inlined AbstractLane.on_lane: it would recompute local_coordinates
        # for every vehicle, and this loop runs several times per step
        half_width = float(lane.width_at(0.0)) / 2.0 + 1.0
        lane_length = float(getattr(lane, "length", INF))
        vehicle_length = float(getattr(lane, "VEHICLE_LENGTH", 5.0))
        front_vehicle = rear_vehicle = None
        front_gap = rear_gap = INF
        for other in self.road.vehicles:
            if other is self.vehicle:
                continue
            s_other, lat_other = lane.local_coordinates(other.position)
            if abs(lat_other) > half_width:
                continue
            if not (-vehicle_length <= s_other < lane_length + vehicle_length):
                continue
            delta = s_other - s_self
            if delta >= 0:
                if delta < front_gap:
                    front_gap, front_vehicle = delta, other
            elif -delta < rear_gap:
                rear_gap, rear_vehicle = -delta, other
        self._cache[key] = (front_vehicle, front_gap, rear_vehicle, rear_gap)
        return self._cache[key]

    # ------------------------------------------------------------------
    # rule-based longitudinal controller
    # ------------------------------------------------------------------

    def _desired_speed(self) -> float:
        """Cruise, ease off while looking for a gap, then follow safely.

        This is the layer that makes "just brake forever" unnecessary: the ego
        always drives as fast as the leader allows, and the policy only has to
        decide whether to go around.
        """
        cruise = float(self.config["cruise_speed"])
        leader = self._leader()
        if leader is None:
            return cruise

        gap = self._front_gap()
        speed = self._forward_speed()
        leader_speed = float(leader.speed)
        ttc = self._ttc(gap, speed - leader_speed)
        time_headway = gap / max(speed, 1.0)

        desired = cruise
        # Ease off to the prepare speed while *hunting* for a gap - but not once
        # a pass is under way. Holding 25 m/s through the attempt caps the
        # closing speed at roughly 4 m/s, so the ego never actually gets past:
        # measured over 37 attempts, blocked was active on 74% of the chase and
        # the median attempt finished 2.2 m still behind the car it set out to
        # pass. The prepare speed is for looking, not for completing.
        if self._blocked() > 0.0 and self._overtake_leader is None:
            desired = min(desired, float(self.config["prepare_speed"]))
        # safe following: match the leader, then drop below it as we close in
        if ttc < float(self.config["follow_ttc"]):
            desired = min(desired, leader_speed)
        if time_headway < float(self.config["safe_time_headway"]):
            desired = min(desired, leader_speed - 3.0)
        if ttc < float(self.config["emergency_ttc"]):
            desired = min(desired, leader_speed - 6.0)
        # The floor is a stall guard for an open road, not a cruise floor. If the
        # following terms above have already pulled the target below it, clipping
        # back up would drive the ego into a slow or stopped leader instead of
        # matching it, so in that case the floor is dropped entirely. Without
        # this the ego cannot come to a stop or follow anything under
        # `min_cruise_speed`, no matter how small the gap gets.
        floor = float(self.config["min_cruise_speed"])
        if desired < floor:
            floor = 0.0
        return float(np.clip(desired, floor, cruise))

    # ------------------------------------------------------------------
    # safety shield
    # ------------------------------------------------------------------

    def _target_lane_index(self, action: int):
        """Lane index the given lateral action would select, or None if invalid."""
        indexes = self.action_type.actions_indexes
        if action not in (indexes["LANE_LEFT"], indexes["LANE_RIGHT"]):
            return None
        offset = -1 if action == indexes["LANE_LEFT"] else 1
        _from, _to, lane_id = self.vehicle.target_lane_index
        lane_count = len(self.road.network.graph[_from][_to])
        candidate = (_from, _to, int(np.clip(lane_id + offset, 0, lane_count - 1)))
        if candidate[2] == lane_id:
            return None
        if not self.road.network.get_lane(candidate).is_reachable_from(
            self.vehicle.position
        ):
            return None
        return candidate

    def _pass_reachable(self) -> bool:
        """Optimistic straight-road estimate for a blocked ego at decision time.

        Assume a constant-speed leader and immediate acceleration up to cruise.
        Keep the original pass metric, including the strict clearance margin.
        """
        leader = self._leader()
        if leader is None or self._blocked() <= 0.0:
            return True
        window = self.config["overtake_window"] / self.config["policy_frequency"]
        horizon = max(0.0, min(window, self.config["duration"] - self.time))
        speed = self._forward_speed()
        accel = self.config["ego_max_accel"]
        ramp = min(horizon, max(0.0, self.config["cruise_speed"] - speed) / accel)
        gain = (speed - float(leader.velocity[0])) * horizon
        gain += accel * ramp * (horizon - 0.5 * ramp)
        return bool(gain > self._front_gap() + self.config["overtake_margin"])

    def _lane_change_safe(self, candidate) -> bool:
        """Apply the same geometric and optional predictive checks to mask and execution."""
        if candidate is None:
            return False
        # never start a second manoeuvre while one is still in progress
        if int(self.vehicle.target_lane_index[2]) != int(self.vehicle.lane_index[2]):
            return False
        front_vehicle, front_gap, rear_vehicle, rear_gap = self._lane_neighbours(
            candidate
        )
        if front_gap < float(self.config["shield_gap_front"]):
            return False
        # pure geometry: never move into a vehicle alongside or just behind
        if rear_gap < float(self.config["shield_rear_geometry"]):
            return False
        ego_speed = self._forward_speed()
        rear_limit = float(self.config["shield_rear_ttc"])
        if rear_limit > 0.0 and rear_vehicle is not None:
            clearance = rear_gap - 0.5 * (self.vehicle.LENGTH + rear_vehicle.LENGTH)
            closing = float(rear_vehicle.velocity[0]) - ego_speed
            if clearance <= 0.0 or self._ttc(clearance, closing) < rear_limit:
                return False
        if self.config["check_pass_window"] and not self._pass_reachable():
            return False
        if front_vehicle is None:
            return True
        if self._ttc(front_gap, ego_speed - float(front_vehicle.speed)) < float(
            self.config["shield_ttc"]
        ):
            return False
        # merging behind a slow vehicle defeats the purpose of the manoeuvre
        return not (
            front_gap < float(self.config["shield_lookahead"])
            and float(front_vehicle.speed) < float(self.config["shield_min_lane_speed"])
        )

    def _shield(self, action: int) -> int:
        """Veto unsafe lateral actions, recording why in `self._shield_mode`.

        Modes: 0 = untouched, 1 = target lane not clear, 2 = still cooling down
        from the previous change.
        """
        self._shield_mode = 0
        if not self.config.get("shield_enabled", True):
            return action

        keep = self.action_type.actions_indexes["IDLE"]
        if action == keep:
            return action
        if self._lane_change_cooldown > 0:
            self._shield_mode = 2
            return keep
        if not self._lane_change_safe(self._target_lane_index(action)):
            self._shield_mode = 1
            return keep
        return action

    def action_mask(self) -> np.ndarray:
        """Per-action availability under the shield, for the observation."""
        saved_mode = self._shield_mode
        mask = np.array(
            [
                1.0 if self._shield(action) == action else 0.0
                for action in range(N_ACTIONS)
            ],
            dtype=np.float32,
        )
        self._shield_mode = saved_mode
        return mask

    # ------------------------------------------------------------------
    # rewards
    # ------------------------------------------------------------------

    def _capture_decision_context(self, action: int) -> None:
        """Snapshot the decision-time facts the reward needs, before _simulate.

        Called once the shield has settled the action, so `shield_intervened` is
        already final. `can_escape` lives here rather than in `_rewards` so that
        both halves of `blocked_keep_penalty` describe the same moment - the one
        at which the policy chose to hold its lane - instead of one half being
        read from a cache and the other recomputed after the world moved on.
        """
        indexes = self.action_type.actions_indexes
        blocked = self._blocked()
        self._decision_ctx = {
            "blocked": blocked,
            # each check scans the whole traffic, so only when it can matter
            "can_escape": blocked > 0.0
            and any(
                self._lane_change_safe(self._target_lane_index(indexes[direction]))
                for direction in ("LANE_LEFT", "LANE_RIGHT")
            ),
            "lane_change_requested": action
            in (indexes["LANE_LEFT"], indexes["LANE_RIGHT"]),
            "valid_lane_change": self._target_lane_index(action) is not None,
            "cooldown_active": self._lane_change_cooldown > 0,
            "shield_intervened": self._shield_intervened,
        }

    def _rewards(self, action: int) -> dict[str, float]:
        """Reward terms, each pinned to an explicit side of the physics update.

        A reward of the form r(s, a, s') legitimately reads both states, but the
        choice has to be deliberate rather than an artefact of what happens to
        sit in the cache. The split used here:

        * **decision time (s)** - was the action legal, was the ego blocked with
          a safe escape available, did the shield have to step in. These judge
          the *choice*, so they must not see the outcome. Read from
          `_decision_ctx`.
        * **post-update (s')** - collision, speed, headway, whether the lane
          actually changed, which lane we ended up in. These judge the *result*,
          so they are read live, after the cache is cleared.
        """
        # The cache was filled before _simulate ran. Drop it so the result terms
        # below are genuinely measured on the state we ended up in, rather than
        # quietly served pre-update leaders and gaps.
        self._cache.clear()
        ctx = self._decision_ctx

        neighbours = self.road.network.all_side_lanes(self.vehicle.lane_index)
        lane = (
            self.vehicle.target_lane_index[2]
            if isinstance(self.vehicle, ControlledVehicle)
            else self.vehicle.lane_index[2]
        )
        forward_speed = self._forward_speed()
        scaled_speed = utils.lmap(
            forward_speed, self.config["reward_speed_range"], [0, 1]
        )

        # result term: how tight the following situation became
        congestion = self._congestion()
        # decision term: how strongly we were being held up when we chose
        blocked = float(ctx["blocked"])

        indexes = self.action_type.actions_indexes
        keep = indexes["IDLE"]
        lane_change_requested = bool(ctx["lane_change_requested"])
        valid_lane_change = bool(ctx["valid_lane_change"])
        lane_change_completed = int(self.vehicle.lane_index[2]) != self._previous_lane
        can_escape = bool(ctx["can_escape"])

        return {
            "collision_reward": float(self.vehicle.crashed),
            "alive_reward": 1.0,
            "right_lane_reward": lane / max(len(neighbours) - 1, 1),
            "high_speed_reward": float(np.clip(scaled_speed, 0, 1)),
            "lane_change_reward": float(valid_lane_change),
            "completed_lane_change_reward": float(lane_change_completed),
            "open_road_change_penalty": float(valid_lane_change and blocked == 0.0),
            "invalid_lane_change_penalty": float(
                lane_change_requested and not valid_lane_change
            ),
            "unnecessary_lane_change_penalty": float(
                lane_change_requested and valid_lane_change and ctx["cooldown_active"]
            ),
            # held the lane while blocked and a safe lane change was available
            "blocked_keep_penalty": blocked * float(can_escape and action == keep),
            # asking the shield for something it had to override
            "shield_violation_penalty": float(ctx["shield_intervened"]),
            "headway_penalty": congestion,
            "on_road_reward": float(self.vehicle.on_road),
        }

    def _reward(self, action: int) -> float:
        rewards = self._rewards(action)
        reward = sum(
            float(self.config.get(name, 0.0)) * value
            for name, value in rewards.items()
            if name != "on_road_reward"
        )
        return reward * rewards["on_road_reward"]

    # ------------------------------------------------------------------
    # gymnasium API
    # ------------------------------------------------------------------

    def reset(self, **kwargs):
        self._cache.clear()
        observation, info = super().reset(**kwargs)
        self._install_ego_dynamics()
        self._previous_lane = int(self.vehicle.lane_index[2])
        self._shield_intervened = False
        self._shield_mode = 0
        self._decision_ctx = dict(EMPTY_DECISION_CTX)
        self._lane_change_cooldown = 0
        self._overtake_leader = None
        self._overtake_blocked = 0.0
        self._overtake_source_lane = int(self.vehicle.lane_index[2])
        self._overtake_countdown = 0
        return observation, info

    def _install_ego_dynamics(self) -> None:
        """Soften the speed tracker and, crucially, clip its acceleration.

        ControlledVehicle applies no acceleration limit at all, so a large speed
        correction turns into an implausible deceleration - far harder than the
        3.0 m/s^2 the IDM traffic brakes at, which is what invites rear-ends.
        """
        vehicle = self.vehicle
        vehicle.KP_A = float(self.config.get("ego_kp_accel", ControlledVehicle.KP_A))
        max_accel = float(self.config["ego_max_accel"])
        max_decel = float(self.config["ego_max_decel"])
        unclipped = type(vehicle).speed_control

        def clipped_speed_control(target_speed):
            return float(
                np.clip(unclipped(vehicle, target_speed), -max_decel, max_accel)
            )

        # instance attribute shadows the bound method for this vehicle only
        vehicle.speed_control = clipped_speed_control

    def _prepare_step(self, action: int):
        """Capture decision-time state and apply the safety shield."""
        self._cache.clear()
        blocked_before = self._blocked()
        leader_before = self._leader()
        lane_before = int(self.vehicle.lane_index[2])
        target_before = int(self.vehicle.target_lane_index[2])
        self.vehicle.target_speed = self._desired_speed()

        requested = int(action)
        applied = self._shield(requested)
        self._shield_intervened = applied != requested
        self._capture_decision_context(applied)
        return (
            requested,
            applied,
            blocked_before,
            leader_before,
            lane_before,
            target_before,
        )

    def _register_overtake_attempt(
        self,
        *,
        target_before: int,
        target_after: int,
        blocked_before: float,
        leader_before,
        lane_before: int,
    ) -> tuple[bool, bool]:
        """Arm a pass attempt, superseding an unresolved older manoeuvre."""
        if target_after == target_before:
            return False, False

        superseded = self._overtake_leader is not None
        if superseded:
            self._overtake_leader = None

        if blocked_before <= 0.0 or leader_before is None:
            return False, superseded

        self._overtake_leader = leader_before
        self._overtake_blocked = blocked_before
        self._overtake_source_lane = lane_before
        self._overtake_countdown = int(self.config["overtake_window"])
        return True, superseded

    def _update_lane_change_cooldown(self, lane_before: int, lane_after: int) -> None:
        if lane_after != lane_before:
            self._lane_change_cooldown = int(self.config["lane_change_cooldown"])
        elif self._lane_change_cooldown > 0:
            self._lane_change_cooldown -= 1

    def _finish_overtake(
        self,
        outcome: str,
        bonus: float = 0.0,
    ) -> tuple[float, str]:
        self._overtake_leader = None
        return bonus, outcome

    def _resolve_overtake(
        self,
        lane_after: int,
        *,
        terminated: bool,
        truncated: bool,
    ) -> tuple[float, str | None]:
        leader = self._overtake_leader
        if leader is None:
            return 0.0, None

        leader_gone = not any(other is leader for other in self.road.vehicles)
        passed = (
            not leader_gone
            and lane_after != self._overtake_source_lane
            and float(self.vehicle.position[0]) - float(leader.position[0])
            > float(self.config["overtake_margin"])
        )
        if passed and not self.vehicle.crashed:
            bonus = float(self.config["overtake_reward"]) * self._overtake_blocked
            bonus += float(self.config["pass_success_reward"])
            return self._finish_overtake("success", bonus)
        if self.vehicle.crashed:
            return self._finish_overtake("crashed")
        if lane_after == self._overtake_source_lane:
            return self._finish_overtake("returned_to_source_lane")
        if leader_gone:
            return self._finish_overtake("lost_leader")

        self._overtake_countdown -= 1
        if self._overtake_countdown <= 0:
            return self._finish_overtake(
                "expired", float(self.config["pass_expired_penalty"])
            )
        if terminated or truncated:
            return self._finish_overtake("episode_ended")
        return 0.0, None

    def _augment_step_info(
        self,
        info: dict,
        *,
        requested: int,
        applied: int,
        blocked_before: float,
        overtake_bonus: float,
        overtake_outcome: str | None,
        overtake_superseded: bool,
        overtake_attempt_started: bool,
    ) -> None:
        info.update(
            {
                "shield_intervened": self._shield_intervened,
                "shield_mode": self._shield_mode,
                "requested_action": requested,
                "applied_action": applied,
                "overtake_bonus": overtake_bonus,
                "overtake_outcome": overtake_outcome,
                "overtake_superseded": overtake_superseded,
                "overtake_attempt_started": overtake_attempt_started,
                "blocked": blocked_before,
                "target_speed": float(self.vehicle.target_speed),
            }
        )

    def step(self, action: int):
        (
            requested,
            applied,
            blocked_before,
            leader_before,
            lane_before,
            target_before,
        ) = self._prepare_step(action)
        observation, reward, terminated, truncated, info = super().step(applied)

        lane_after = int(self.vehicle.lane_index[2])
        target_after = int(self.vehicle.target_lane_index[2])
        attempt_started, superseded = self._register_overtake_attempt(
            target_before=target_before,
            target_after=target_after,
            blocked_before=blocked_before,
            leader_before=leader_before,
            lane_before=lane_before,
        )
        self._update_lane_change_cooldown(lane_before, lane_after)
        overtake_bonus, overtake_outcome = self._resolve_overtake(
            lane_after,
            terminated=terminated,
            truncated=truncated,
        )
        reward += overtake_bonus
        self._previous_lane = lane_after
        self._augment_step_info(
            info,
            requested=requested,
            applied=applied,
            blocked_before=blocked_before,
            overtake_bonus=overtake_bonus,
            overtake_outcome=overtake_outcome,
            overtake_superseded=superseded,
            overtake_attempt_started=attempt_started,
        )
        return observation, reward, terminated, truncated, info


# Shared feature positions for the traffic-aware rule and the learned policy.
BLOCKED_FLAG = 0
LEFT_MARGIN = 9
RIGHT_MARGIN = 13
N_FEATURES = 15


def decision_features(road: HighwayLaneChangeEnv) -> np.ndarray:
    """Straight-road features from the current state only, before choosing an action.

    Estimate longitudinal room in each adjacent lane at the end of the
    remaining pass window. A negative margin means that following the target
    leader at the desired headway would leave us short of the pass line.
    This estimate is a policy input only. It never vetoes an action.
    """
    cfg = road.config
    window = cfg["overtake_window"] / cfg["policy_frequency"]
    horizon = max(0.0, min(window, cfg["duration"] - road.time))
    speed = road._forward_speed()
    cruise = cfg["cruise_speed"]
    leader = road._leader()
    blocked = road._blocked()
    lead_speed = float(leader.velocity[0]) if leader is not None else cruise
    pass_line = (
        road._front_gap() + cfg["overtake_margin"] + horizon * lead_speed
        if leader is not None
        else horizon * cruise
    )
    # The first speed command is fixed before a lateral decision takes effect.
    dt = min(1.0 / cfg["policy_frequency"], horizon)
    dv = np.clip(
        road._desired_speed() - speed,
        -cfg["ego_max_decel"] * dt,
        cfg["ego_max_accel"] * dt,
    )
    ramp = min(horizon - dt, max(0.0, cruise - speed - dv) / cfg["ego_max_accel"])
    progress = (speed + 0.5 * dv) * dt + (speed + dv) * (horizon - dt)
    progress += cfg["ego_max_accel"] * ramp * (horizon - dt - 0.5 * ramp)
    features = [
        float(blocked > 0),
        blocked,
        horizon / window,
        (speed - lead_speed) / 10,
        (speed - cruise) / 10,
        road._front_gap() / 100,
        (progress - pass_line) / 25,
    ]
    for name in ("LANE_LEFT", "LANE_RIGHT"):
        lane = road._target_lane_index(road.action_type.actions_indexes[name])
        if lane is None:
            features.extend([0.0] * 4)
            continue
        front, gap, rear, rear_gap = road._lane_neighbours(lane)
        lane_speed = float(front.velocity[0]) if front is not None else cruise
        room = gap + lane_speed * (horizon - cfg["safe_time_headway"])
        rear_speed = float(rear.velocity[0]) if rear is not None else speed
        features.extend(
            [
                gap / 100,
                (lane_speed - lead_speed) / 10,
                (min(progress, room) - pass_line) / 25,
                (rear_gap + (speed - rear_speed) * cfg["shield_ttc"]) / 50,
            ]
        )
    return np.clip(np.asarray(features, dtype=np.float32), -1, 1)


class ActionMaskObservation(gym.ObservationWrapper):
    """Append the shield's action-availability mask to the observation.

    Without this the policy cannot tell which actions the shield would actually
    let through, so it keeps taking credit for actions that were never executed.
    """

    def __init__(self, env: gym.Env) -> None:
        super().__init__(env)
        base = env.observation_space
        self.use_features = env.unwrapped.config["decision_features"]
        size = N_FEATURES if self.use_features else int(np.prod(base.shape))
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(size + N_ACTIONS,), dtype=np.float32
        )

    def observation(self, observation):
        flat = (
            decision_features(self.env.unwrapped)
            if self.use_features
            else np.asarray(observation, dtype=np.float32).ravel()
        )
        return np.concatenate([flat, self.env.unwrapped.action_mask()]).astype(
            np.float32
        )

    def action_masks(self) -> np.ndarray:
        """Boolean mask consumed by sb3-contrib's MaskablePPO."""
        return self.env.unwrapped.action_mask().astype(bool)


if ENV_ID not in gym.registry:
    gym.register(id=ENV_ID, entry_point=HighwayLaneChangeEnv)


def make_env(
    *,
    render_mode: str | None = None,
    seed: int | None = None,
    config: dict | None = None,
) -> gym.Env:
    """Create the configured custom highway environment."""
    settings = ENV_CONFIG if config is None else config
    validate_env_config(settings)
    env = gym.make(ENV_ID, config=settings, render_mode=render_mode)
    if settings.get("action_mask_observation", True):
        env = ActionMaskObservation(env)
    if seed is not None:
        env.reset(seed=seed)
        env.action_space.seed(seed)
    return env
