"""보정한 머리 중심의 가로 위치로 중앙·좌우 회피 구간을 판단한다."""

from collections import deque
from dataclasses import dataclass, field
import math
from statistics import median

from punch_features import pose_point_valid


@dataclass(frozen=True)
class HeadObservation:
    x: float
    shoulder_width: float
    left_sign: int = 1
    y: float = 0.0

    def valid(self):
        return (all(math.isfinite(v) for v in (self.x, self.y, self.shoulder_width))
                and self.shoulder_width >= 20 and self.left_sign in (-1, 1))


def head_observation(pose, width, height):
    if len(pose) < 25 or not all(pose_point_valid(pose[i]) for i in (0, 11, 12)):
        return None
    shoulder_width = math.hypot((pose[11].x - pose[12].x) * width, (pose[11].y - pose[12].y) * height)
    if shoulder_width < 20 or abs(pose[11].x - pose[12].x) * width < 15:
        return None
    if all(pose_point_valid(pose[i]) for i in (7, 8)):
        x, y = (pose[7].x + pose[8].x) / 2, (pose[7].y + pose[8].y) / 2
    else:
        x, y = pose[0].x, pose[0].y
    return HeadObservation(x * width, shoulder_width, 1 if pose[11].x > pose[12].x else -1, y * height)


@dataclass(frozen=True)
class DodgeConfig:
    calibration_seconds: float = .7
    calibration_samples: int = 8
    threshold: float = .26
    center_threshold: float = .20
    confirm_seconds: float = .04
    center_seconds: float = .10
    tracking_gap_seconds: float = .35
    smoothing_seconds: float = .04


@dataclass(frozen=True)
class DodgeEvent:
    side: str
    timestamp: float
    cycle: int
    kind: str = "side"
    start_side: str | None = None


@dataclass(frozen=True)
class DodgeStatus:
    state: str
    offset: float
    calibration: float
    counts: dict
    tracked: bool
    vertical: float = 0.0  # 머리 점 표시용이며 회피 조건에는 사용하지 않는다.
    active: bool = False
    motions: dict = field(default_factory=dict)
    last_event: DodgeEvent | None = None
    threshold: float = .26
    center_threshold: float = .20
    anchor_x: float | None = None
    anchor_y: float = 0.0
    shoulder_width: float = 0.0
    left_sign: int = 1


class DodgeDetector:
    def __init__(self, config=None):
        self.config = config or DodgeConfig()
        self.state = "CALIBRATING"
        self.samples = deque()
        self.baseline = None
        self.offset = self.vertical = 0.0
        self.counts = {"left": 0, "right": 0}
        self.last_call = self.last_valid = None
        self.tracked = False
        self.cycle, self.last_event = 0, None
        self.candidate = self.candidate_since = self.center_since = None
        self.last_counted_side = None

    @property
    def motions(self):
        return {"side_left": self.counts["left"], "side_right": self.counts["right"]}

    def snapshot(self):
        progress = 1.0 if self.baseline else 0.0
        if self.samples and not self.baseline:
            progress = min(1, (self.samples[-1][0] - self.samples[0][0]) / self.config.calibration_seconds)
        active = (self.tracked and self.state in ("LEFT", "RIGHT")
                  and abs(self.offset) >= self.config.threshold)
        base = self.baseline
        return DodgeStatus(self.state, self.offset, progress, dict(self.counts), self.tracked,
                           self.vertical, active, self.motions, self.last_event,
                           self.config.threshold, self.config.center_threshold,
                           base.x if base else None, base.y if base else 0,
                           base.shoulder_width if base else 0, base.left_sign if base else 1)

    def update(self, now, observation):
        if not math.isfinite(now):
            raise ValueError("timestamp must be finite")
        if self.last_call is not None and now <= self.last_call:
            return ()
        self.last_call = now
        if observation is None or not observation.valid():
            self.tracked = False
            self.candidate = self.candidate_since = self.center_since = None
            self.samples.clear()
            self.state = "TRACKING_LOST" if self.baseline else "CALIBRATING"
            return ()
        gap = None if self.last_valid is None else now - self.last_valid
        discontinuity = gap is not None and gap > self.config.tracking_gap_seconds
        if discontinuity:
            self.candidate = self.candidate_since = self.center_since = None
            self.samples.clear()
            self.state = "CENTER" if self.baseline else "CALIBRATING"
        self.tracked, self.last_valid = True, now
        if self.baseline is None:
            self.samples.append((now, observation))
            while now - self.samples[0][0] > self.config.calibration_seconds + .3:
                self.samples.popleft()
            values = [v for _, v in self.samples]
            scale = median(v.shoulder_width for v in values)
            unstable = (max(v.x for v in values) - min(v.x for v in values) > scale * .10
                        or any(v.left_sign != values[0].left_sign for v in values))
            if unstable:
                self.samples.clear()
                self.samples.append((now, observation))
            elif len(values) >= self.config.calibration_samples and now - self.samples[0][0] >= self.config.calibration_seconds:
                self.baseline = HeadObservation(median(v.x for v in values), scale, values[0].left_sign, median(v.y for v in values))
                self.samples.clear()
                self.state = "CENTER"
            return ()
        if observation.left_sign != self.baseline.left_sign:
            self.tracked = False
            self.state = "TRACKING_LOST"
            self.candidate = self.candidate_since = self.center_since = None
            return ()
        raw_x = (observation.x - self.baseline.x) / self.baseline.shoulder_width * self.baseline.left_sign
        raw_y = (observation.y - self.baseline.y) / self.baseline.shoulder_width
        alpha = 1 if gap is None or discontinuity else 1 - math.exp(-gap / self.config.smoothing_seconds)
        self.offset += alpha * (raw_x - self.offset)
        self.vertical += alpha * (raw_y - self.vertical)
        side = ("left" if min(self.offset, raw_x) >= self.config.threshold else
                "right" if max(self.offset, raw_x) <= -self.config.threshold else None)
        if side is None:
            self.state = "CENTER"
            self.candidate = self.candidate_since = None
            if abs(self.offset) <= self.config.center_threshold:
                self.center_since = now if self.center_since is None else self.center_since
                if now - self.center_since >= self.config.center_seconds:
                    self.last_counted_side = None
            else:
                self.center_since = None
            return ()
        self.center_since = None
        if side != self.candidate:
            self.candidate, self.candidate_since = side, now
            self.state = "CENTER"
        if now - self.candidate_since < self.config.confirm_seconds:
            return ()
        self.state = side.upper()
        if self.last_counted_side == side:
            return ()
        self.last_counted_side = side
        self.counts[side] += 1
        self.cycle += 1
        self.last_event = DodgeEvent(side, now, self.cycle)
        return (self.last_event,)
