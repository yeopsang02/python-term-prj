"""게임 입력 정의: 좌우 숙임·복귀는 더킹, 아래를 지나 반대쪽 상승은 위빙."""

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
    threshold: float = .16
    duck_depth: float = .14
    rise_threshold: float = .07
    low_cross_depth: float = .08
    weave_span: float = .28
    center_threshold: float = .08
    confirm_seconds: float = .04
    rise_seconds: float = .06
    center_seconds: float = .12
    max_motion_seconds: float = 3.0
    tracking_gap_seconds: float = .35
    smoothing_seconds: float = .05


@dataclass(frozen=True)
class DodgeEvent:
    side: str  # 더킹 방향 또는 위빙의 도착 방향
    timestamp: float
    cycle: int
    kind: str = "duck"
    start_side: str | None = None


@dataclass(frozen=True)
class DodgeStatus:
    state: str
    offset: float
    calibration: float
    counts: dict
    tracked: bool
    vertical: float = 0.0
    active: bool = False
    motions: dict = field(default_factory=dict)
    last_event: DodgeEvent | None = None


class DodgeDetector:
    def __init__(self, config=None):
        self.config = config or DodgeConfig()
        self.state = "CALIBRATING"
        self.samples = deque()
        self.baseline = None
        self.offset = self.vertical = 0.0
        self.counts = {"left": 0, "right": 0}
        self.motions = {"duck_left": 0, "duck_right": 0, "weave_left_to_right": 0, "weave_right_to_left": 0}
        self.last_call = self.last_valid = None
        self.tracked = False
        self.cycle, self.last_event = 0, None
        self.center_since = self.low_since = self.rise_since = None
        self.high_side = self.origin = self.excursion_side = None
        self.started = None
        self.min_x = self.max_x = self.peak_depth = self.exit_x = 0.0
        self.low_crossed = False

    def snapshot(self):
        progress = 1.0 if self.baseline else 0.0
        if self.samples and not self.baseline:
            progress = min(1, (self.samples[-1][0] - self.samples[0][0]) / self.config.calibration_seconds)
        return DodgeStatus(self.state, self.offset, progress, dict(self.counts), self.tracked,
                           self.vertical, self.tracked and self.vertical >= self.config.duck_depth,
                           dict(self.motions), self.last_event)

    def _clear_motion(self):
        self.center_since = self.low_since = self.rise_since = self.started = None
        self.high_side = self.origin = self.excursion_side = None
        self.low_crossed = False

    def _lost(self):
        self.state = "WAIT_CENTER" if self.baseline else "CALIBRATING"
        self.samples.clear()
        self._clear_motion()

    def _side(self, x):
        return "left" if x >= self.config.threshold else "right" if x <= -self.config.threshold else None

    def _finish(self, now):
        end = self._side(self.offset)
        opposite = self.origin is not None and end is not None and end != self.origin
        kind, side = None, None
        if opposite:
            if self.low_crossed and self.max_x - self.min_x >= self.config.weave_span:
                kind, side = "weave", end
        elif self.excursion_side and (end is None or end == self.excursion_side):
            kind, side = "duck", self.excursion_side
        self.exit_x = self.offset
        self.state, self.center_since = "RECOVER", None
        if kind is None:
            return ()
        self.cycle += 1
        self.counts[side] += 1
        key = f"duck_{side}" if kind == "duck" else f"weave_{self.origin}_to_{side}"
        self.motions[key] += 1
        self.last_event = DodgeEvent(side, now, self.cycle, kind, self.origin if kind == "weave" else side)
        return (self.last_event,)

    def update(self, now, observation):
        if not math.isfinite(now):
            raise ValueError("timestamp must be finite")
        if self.last_call is not None and now <= self.last_call:
            return ()
        self.last_call = now
        if observation is None or not observation.valid():
            self.tracked = False
            self.low_since = self.rise_since = self.center_since = None
            self.samples.clear()
            if self.last_valid is not None and now - self.last_valid > self.config.tracking_gap_seconds:
                self._lost()
            return ()
        gap = None if self.last_valid is None else now - self.last_valid
        if gap is not None and gap > self.config.tracking_gap_seconds:
            self._lost()
        self.tracked, self.last_valid = True, now
        if self.baseline is None:
            self.samples.append((now, observation))
            while now - self.samples[0][0] > self.config.calibration_seconds + .3:
                self.samples.popleft()
            values = [v for _, v in self.samples]
            scale = median(v.shoulder_width for v in values)
            unstable = (any(max(getattr(v, axis) for v in values) - min(getattr(v, axis) for v in values) > scale * .10
                            for axis in ("x", "y")) or any(v.left_sign != values[0].left_sign for v in values))
            if unstable:
                self.samples.clear()
                self.samples.append((now, observation))
            elif len(values) >= self.config.calibration_samples and now - self.samples[0][0] >= self.config.calibration_seconds:
                self.baseline = HeadObservation(median(v.x for v in values), scale, values[0].left_sign, median(v.y for v in values))
                self.samples.clear()
                self.state = "READY"
            return ()
        if observation.left_sign != self.baseline.left_sign:
            self.tracked = False
            self._lost()
            return ()
        raw_x = (observation.x - self.baseline.x) / self.baseline.shoulder_width * self.baseline.left_sign
        raw_y = (observation.y - self.baseline.y) / self.baseline.shoulder_width
        alpha = 1 if gap is None or gap > self.config.tracking_gap_seconds else 1 - math.exp(-gap / self.config.smoothing_seconds)
        self.offset += alpha * (raw_x - self.offset)
        self.vertical += alpha * (raw_y - self.vertical)
        upright = abs(self.vertical) <= self.config.rise_threshold
        centered = abs(self.offset) <= self.config.center_threshold and upright

        if self.state in ("RECOVER", "WAIT_CENTER"):
            # 위빙은 끝 자세에서 반대 방향 위빙을 이어갈 수 있다.
            recovered = centered or (self.state == "RECOVER" and upright and abs(self.offset - self.exit_x) <= .10)
            if recovered:
                self.center_since = now if self.center_since is None else self.center_since
                if now - self.center_since >= self.config.center_seconds:
                    self._clear_motion()
                    self.high_side = self._side(self.offset)
                    self.state = "READY"
            else:
                self.center_since = None
            return ()

        if self.state == "READY":
            if upright:
                self.high_side = self._side(self.offset)
            if self.vertical >= self.config.duck_depth and raw_y >= self.config.duck_depth:
                self.low_since = now if self.low_since is None else self.low_since
                if now - self.low_since >= self.config.confirm_seconds:
                    self.state, self.started = "LOW", now
                    self.origin = self.high_side
                    self.excursion_side = self._side(self.offset)
                    self.min_x = self.max_x = self.offset
                    if self.origin:
                        origin_x = self.config.threshold * (1 if self.origin == "left" else -1)
                        self.min_x, self.max_x = min(self.min_x, origin_x), max(self.max_x, origin_x)
                    self.peak_depth = self.vertical
                    self.low_crossed = False
            else:
                self.low_since = None
            if self.state != "LOW":
                return ()

        if now - self.started > self.config.max_motion_seconds:
            self._lost()
            return ()
        self.peak_depth = max(self.peak_depth, self.vertical)
        self.min_x, self.max_x = min(self.min_x, self.offset), max(self.max_x, self.offset)
        if self.vertical >= self.config.low_cross_depth:
            if self._side(self.offset):
                self.excursion_side = self._side(self.offset)
            if self.origin == "left" and self.offset <= 0 or self.origin == "right" and self.offset >= 0:
                self.low_crossed = True
        if upright:
            self.rise_since = now if self.rise_since is None else self.rise_since
            if now - self.rise_since >= self.config.rise_seconds:
                return self._finish(now)
        else:
            self.rise_since = None
        return ()
