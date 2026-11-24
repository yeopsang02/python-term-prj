"""짧은 몸통 상대 좌표 기록으로 훅·어퍼컷 후보를 찾는다. 타격 집계는 하지 않는다."""

from collections import deque
from dataclasses import dataclass


@dataclass(frozen=True)
class MotionDecision:
    kind: str | None = None
    pending: bool = False


class PunchMotion:
    def __init__(self, side, config):
        self.sign = 1 if side == "left" else -1
        self.config = config
        self.samples = deque()
        self.metrics = {}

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

    def decide(self, now, observation, baseline, score, fist_recent, reference=None):
        self.metrics = {"fist_recent": bool(fist_recent)}
        if not observation.has_motion or not baseline.has_motion or len(self.samples) < 2 or not fist_recent:
            return MotionDecision()
        if observation.arm_tracked and observation.angle > 150:
            return MotionDecision()
        x, y = observation.wrist_x, observation.wrist_y
        low = max(self.samples, key=lambda sample: (sample[2], sample[0]))
        outside = max(self.samples, key=lambda sample: (sample[1] * self.sign, sample[0]))
        rise, drop = low[2] - y, low[2] - baseline.wrist_y
        inward, vertical = (outside[1] - x) * self.sign, abs(y - outside[2])
        rise_time, hook_time = now - low[0], now - outside[0]
        approach = (baseline.hand_scale > 0 and baseline.hand_extent > 0
                    and observation.hand_scale >= baseline.hand_scale * 1.6
                    and observation.hand_extent >= baseline.hand_extent * 1.3)
        outward_preparation = (outside[1] - baseline.wrist_x) * self.sign >= .08
        beyond_reference = (reference is not None and reference.has_motion
                            and (reference.wrist_x - x) * self.sign >= .10)
        hand_missing = observation.hand_scale <= 0 or observation.hand_extent <= 0
        self.metrics.update({"inward": round(inward, 3), "rise": round(rise, 3), "drop": round(drop, 3),
                             "approach": bool(approach), "hand_missing": hand_missing,
                             "outward_preparation": outward_preparation})
        upper_endpoint = y <= baseline.wrist_y - .08 or score >= .35 and y <= baseline.wrist_y + .04
        upper = (drop >= self.config.upper_drop and rise >= self.config.upper_rise
                 and rise_time >= self.config.min_extend_seconds and rise / rise_time >= .65
                 and abs(x - low[1]) <= max(.18, rise * .65) and upper_endpoint)
        hook = (inward >= self.config.hook_travel and hook_time >= self.config.min_extend_seconds
                and inward / hook_time >= .55 and vertical <= max(.20, inward * .80)
                and outside[1] * self.sign >= baseline.wrist_x * self.sign - .10
                and (not approach or outward_preparation)
                and (not hand_missing or outward_preparation or beyond_reference))
        if drop >= self.config.upper_drop and rise >= .10 and abs(x - low[1]) < rise * .8:
            hook = False
        if observation.attack_band and upper:
            return MotionDecision("uppercut")
        if observation.attack_band and hook:
            return MotionDecision("hook")
        # 명확한 곡선 준비 동작일 때만 직선 펀치를 잠깐 보류한다.
        pending_upper = drop >= self.config.upper_drop and y > baseline.wrist_y - .08
        pending_hook = (inward >= .10 and vertical <= max(.16, inward * .8)
                        and (not approach or outward_preparation or hook_time <= .10))
        return MotionDecision(pending=pending_upper or pending_hook)
