"""짧은 몸통 상대 좌표 기록으로 훅·어퍼컷 후보를 찾는다. 타격 집계는 하지 않는다."""

from collections import deque
from dataclasses import dataclass


@dataclass(frozen=True)
class MotionDecision:
    kind: str | None = None
    pending: bool = False


@dataclass(frozen=True)
class CurveProfile:
    angle_min: float
    angle_max: float
    travel: float
    drop: float

    def accepts_angle(self, observation):
        return not observation.arm_tracked or self.angle_min <= observation.angle <= self.angle_max


@dataclass(frozen=True)
class WristPath:
    low: tuple | None
    outside: tuple
    rise: float
    drop: float
    inward: float
    vertical: float
    diagonal_inward: float


class PunchMotion:
    def __init__(self, side, config):
        self.sign = 1 if side == "left" else -1
        self.config = config
        self.samples = deque()
        self.metrics = {}
        self.profiles = {}

    def clear(self):
        self.samples.clear()
        self.metrics = {}

    def observe(self, now, observation):
        if not observation.has_motion:
            return
        if self.samples and now - self.samples[-1][0] > self.config.tracking_gap_seconds:
            self.clear()
        self.samples.append((now, observation.wrist_x, observation.wrist_y))
        while self.samples and now - self.samples[0][0] > self.config.motion_window:
            self.samples.popleft()

    def path(self, observation, baseline):
        if not observation.has_motion or not baseline.has_motion or len(self.samples) < 2:
            return None
        x, y = observation.wrist_x, observation.wrist_y
        own_side = (sample for sample in self.samples if sample[1] * self.sign >= .12)
        low = max(own_side, key=lambda sample: (sample[2], sample[1] * self.sign, sample[0]), default=None)
        outside = max(self.samples, key=lambda sample: (sample[1] * self.sign, sample[0]))
        rise = low[2] - y if low else 0.0
        drop = low[2] - baseline.wrist_y if low else 0.0
        diagonal_inward = (low[1] - x) * self.sign if low else 0.0
        return WristPath(low, outside, rise, drop, (outside[1] - x) * self.sign,
                         abs(y - outside[2]), diagonal_inward)

    def upper_slope(self, path, drop_min):
        return (path.drop >= drop_min and path.diagonal_inward >= .12
                and path.rise >= max(.14, .40 * path.diagonal_inward))

    def upper_path(self, path, observation, baseline, rise_min, drop_min):
        return (self.upper_slope(path, drop_min) and path.diagonal_inward >= .26
                and path.rise >= rise_min and observation.wrist_y <= baseline.wrist_y - .05
                and observation.wrist_x * self.sign <= .04)

    def hook_path(self, path, observation, travel_min, drop_min):
        # 대각선으로 올라오기 시작한 주먹은 몸 중앙을 통과하는 순간에도 훅으로 세지 않는다.
        diagonal = (path.drop >= min(.10, drop_min) and path.diagonal_inward >= .16
                    and path.rise >= max(.16, .34 * path.diagonal_inward))
        return (path.inward >= travel_min and path.vertical <= max(.16, .42 * path.inward)
                and path.outside[1] * self.sign >= .12
                and observation.wrist_x * self.sign <= .04
                and not diagonal)

    def decide(self, now, observation, baseline, fist_recent, reference=None):
        self.metrics = {"fist_recent": bool(fist_recent)}
        path = self.path(observation, baseline) if fist_recent else None
        if path is None:
            return MotionDecision()
        hook_profile, upper_profile = self.profiles.get("hook"), self.profiles.get("uppercut")
        default_angle = not observation.arm_tracked or observation.angle <= 150
        hook_angle = hook_profile.accepts_angle(observation) if hook_profile else default_angle
        upper_angle = upper_profile.accepts_angle(observation) if upper_profile else default_angle
        if not (hook_angle or upper_angle):
            return MotionDecision()
        x = observation.wrist_x
        outside = path.outside
        upper_drop = upper_profile.drop if upper_profile else self.config.upper_drop
        upper_rise = upper_profile.travel if upper_profile else self.config.upper_rise
        hook_travel = hook_profile.travel if hook_profile else self.config.hook_travel
        rise_time = now - path.low[0] if path.low else 0.0
        hook_time = now - outside[0]
        approach = (baseline.hand_scale > 0 and baseline.hand_extent > 0
                    and observation.hand_scale >= baseline.hand_scale * 1.6
                    and observation.hand_extent >= baseline.hand_extent * 1.3)
        outward_preparation = (outside[1] - baseline.wrist_x) * self.sign >= .08
        beyond_straight = (reference.wrist_x - x) * self.sign if reference is not None and reference.has_motion else 0.0
        bent = observation.arm_tracked and observation.angle <= 125
        # 정면 접근 중에는 손목 한 프레임만 옆으로 튄 경우와 실제 옆 경로를 구분한다.
        has_sweep_step = approach and beyond_straight >= .06 and any(
            point[0] > outside[0] and (outside[1] - point[1]) * self.sign >= .08
            and (point[1] - x) * self.sign >= .04
            for point in self.samples
        )
        hook_approach_ok = (not approach or outward_preparation
                           or (has_sweep_step and (
                               (hook_profile is not None and beyond_straight >= .10)
                               or (bent and beyond_straight >= .14))))
        hand_missing = observation.hand_scale <= 0 or observation.hand_extent <= 0
        self.metrics.update({"inward": round(path.inward, 3), "rise": round(path.rise, 3), "drop": round(path.drop, 3),
                             "diagonal_inward": round(path.diagonal_inward, 3),
                             "approach": bool(approach), "hand_missing": hand_missing,
                             "outward_preparation": outward_preparation})
        upper = (upper_angle and self.upper_path(path, observation, baseline, upper_rise, upper_drop)
                 and rise_time >= self.config.min_extend_seconds and path.rise / rise_time >= .65)
        hook = (hook_angle and self.hook_path(path, observation, hook_travel, upper_drop)
                and hook_time >= self.config.min_extend_seconds and path.inward / hook_time >= .55
                and hook_approach_ok
                and (not hand_missing or outward_preparation or beyond_straight >= .10))
        if observation.attack_band and upper:
            return MotionDecision("uppercut")
        if observation.attack_band and hook:
            return MotionDecision("hook")
        # 명확한 곡선 준비 동작일 때만 직선 펀치를 잠깐 보류한다.
        pending_upper = (self.upper_slope(path, upper_drop)
                         or (path.drop >= upper_drop and observation.wrist_y > baseline.wrist_y - .05 and not approach))
        pending_hook = (path.inward >= .10 and path.vertical <= max(.16, path.inward * .42)
                        and (hook_approach_ok or hook_time <= .10))
        early_crossing = (has_sweep_step and bent and path.inward >= .22 and path.vertical <= .14
                          and x * self.sign <= .16)
        return MotionDecision(pending=pending_upper or pending_hook or early_crossing)
