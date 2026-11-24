"""넓은 좌우 위치 회피에 낮은 중앙 통과를 연결해 위빙을 판단한다."""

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
    weave_drop: float = .12
    weave_hold: float = .06
    weave_rise: float = .10
    weave_seconds: float = 1.8
    weave_start_window: float = .5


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
    vertical: float = 0.0  # 보정 높이에서 내려간 거리 / 보정 어깨 너비
    active: bool = False
    motions: dict = field(default_factory=dict)
    last_event: DodgeEvent | None = None
    threshold: float = .26
    center_threshold: float = .20
    anchor_x: float | None = None
    anchor_y: float = 0.0
    shoulder_width: float = 0.0
    left_sign: int = 1
    weaving: bool = False
    weave_origin: str | None = None
    weave_threshold: float = .12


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
        self.weaves = {"left_to_right": 0, "right_to_left": 0}
        self._clear_weave()

    def _clear_weave(self):
        self.weaving = False
        self.weave_origin = self.weave_origin_at = self.weave_origin_x = None
        self.weave_started = self.weave_low_since = None
        self.weave_crossed = False

    @property
    def motions(self):
        return {"side_left": self.counts["left"], "side_right": self.counts["right"],
                "weave_left_to_right": self.weaves["left_to_right"],
                "weave_right_to_left": self.weaves["right_to_left"]}

    def snapshot(self):
        progress = 1.0 if self.baseline else 0.0
        if self.samples and not self.baseline:
            progress = min(1, (self.samples[-1][0] - self.samples[0][0]) / self.config.calibration_seconds)
        active = self.tracked and (self.weaving or self.state in ("LEFT", "RIGHT")
                                  and abs(self.offset) >= self.config.threshold)
        base = self.baseline
        return DodgeStatus(self.state, self.offset, progress, dict(self.counts), self.tracked,
                           self.vertical, active, self.motions, self.last_event,
                           self.config.threshold, self.config.center_threshold,
                           base.x if base else None, base.y if base else 0,
                           base.shoulder_width if base else 0, base.left_sign if base else 1,
                           self.weaving, self.weave_origin, self.config.weave_drop)

    def update(self, now, observation):
        if not math.isfinite(now):
            raise ValueError("timestamp must be finite")
        if self.last_call is not None and now <= self.last_call:
            return ()
        self.last_call = now
        if observation is None or not observation.valid():
            self._clear_weave()
            self.tracked = False
            self.candidate = self.candidate_since = self.center_since = None
            self.samples.clear()
            self.state = "TRACKING_LOST" if self.baseline else "CALIBRATING"
            return ()
        gap = None if self.last_valid is None else now - self.last_valid
        discontinuity = gap is not None and gap > self.config.tracking_gap_seconds
        if discontinuity:
            self._clear_weave()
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
            self._clear_weave()
            self.tracked = False
            self.state = "TRACKING_LOST"
            self.candidate = self.candidate_since = self.center_since = None
            return ()
        raw_x = (observation.x - self.baseline.x) / self.baseline.shoulder_width * self.baseline.left_sign
        raw_y = (observation.y - self.baseline.y) / self.baseline.shoulder_width
        alpha = 1 if gap is None or discontinuity else 1 - math.exp(-gap / self.config.smoothing_seconds)
        self.offset += alpha * (raw_x - self.offset)
        self.vertical += alpha * (raw_y - self.vertical)
        events = self._update_position(now, raw_x)
        return events + self._update_weave(now, raw_x, raw_y)

    def _update_position(self, now, raw_x):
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

    def _arm_weave(self, side, now):
        self.weave_origin, self.weave_origin_at = side, now
        self.weave_origin_x = self.offset

    def _update_weave(self, now, raw_x, raw_y):
        self.weaving = False
        confirmed = self.state.lower() if self.state in ("LEFT", "RIGHT") else None
        upright = max(self.vertical, raw_y) <= self.config.weave_rise
        lowered = min(self.vertical, raw_y) >= self.config.weave_drop
        low_hold = min(self.vertical, raw_y) >= self.config.weave_hold

        if self.weave_started is not None:
            origin = self.weave_origin
            destination = "right" if origin == "left" else "left"
            sign = 1 if origin == "left" else -1
            if now - self.weave_started > self.config.weave_seconds:
                self._clear_weave()
            else:
                travel = (self.weave_origin_x - self.offset) * sign
                if low_hold and min(self.offset * sign, raw_x * sign) <= 0:
                    self.weave_crossed = True
                if confirmed == destination and self.weave_crossed and upright:
                    self.weaves[f"{origin}_to_{destination}"] += 1
                    self.cycle += 1
                    self.last_event = DodgeEvent(destination, now, self.cycle, "weave", origin)
                    self._clear_weave()
                    self._arm_weave(destination, now)
                    return (self.last_event,)
                if low_hold:
                    self.weaving = travel >= .06
                    return ()
                # 반대쪽 경계 도착 후 일어날 때는 짧은 위치 확인을 기다린다.
                if self.candidate == destination or raw_x * sign <= -self.config.threshold:
                    return ()
                self._clear_weave()  # 중앙에서 머리를 들면 회피를 유지하지 않는다.

        if confirmed and upright:
            self._arm_weave(confirmed, now)
            self.weave_low_since = None
        elif raw_y <= self.config.weave_hold and abs(self.offset) <= self.config.center_threshold:
            self._clear_weave()  # 서서 중앙에 돌아온 뒤의 별도 숙임을 연결하지 않는다.
        elif self.weave_origin is not None:
            if now - self.weave_origin_at > self.config.weave_start_window:
                self._clear_weave()
            elif lowered:
                self.weave_low_since = now if self.weave_low_since is None else self.weave_low_since
                if now - self.weave_low_since >= self.config.confirm_seconds:
                    self.weave_started = self.weave_low_since
                    # 같은 프레임에 중앙을 지났어도 다음 UI 프레임을 기다리지 않는다.
                    return self._update_weave(now, raw_x, raw_y)
            else:
                self.weave_low_since = None
        return ()
