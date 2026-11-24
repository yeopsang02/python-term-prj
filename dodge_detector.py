"""보정한 머리 위치에서 사용자의 실제 좌우 회피를 판정한다."""

from collections import deque
from dataclasses import dataclass
import math
from statistics import median

from punch_features import pose_point_valid


@dataclass(frozen=True)
class HeadObservation:
    x: float
    shoulder_width: float
    left_sign: int = 1  # 원본 영상에서 사용자의 왼쪽 방향. 화면 거울 보기와 독립.

    def valid(self):
        return math.isfinite(self.x) and math.isfinite(self.shoulder_width) and self.shoulder_width >= 20 and self.left_sign in (-1, 1)


def head_observation(pose, width, height):
    if len(pose) < 25 or not all(pose_point_valid(pose[i]) for i in (0, 11, 12)):
        return None
    shoulder_width = math.hypot((pose[11].x - pose[12].x) * width, (pose[11].y - pose[12].y) * height)
    if shoulder_width < 20 or abs(pose[11].x - pose[12].x) * width < 15:
        return None
    # 양쪽 귀가 보이면 귀 중심을 사용해 고개 돌리기의 영향을 줄인다.
    x = ((pose[7].x + pose[8].x) / 2 if all(pose_point_valid(pose[i]) for i in (7, 8)) else pose[0].x)
    return HeadObservation(x * width, shoulder_width, 1 if pose[11].x > pose[12].x else -1)


@dataclass(frozen=True)
class DodgeConfig:
    calibration_seconds: float = .7
    calibration_samples: int = 8
    threshold: float = .16   # 보정 시 어깨 너비의 16%만 옮겨도 회피 인정
    center_threshold: float = .08
    confirm_seconds: float = .04
    center_seconds: float = .12
    tracking_gap_seconds: float = .35
    smoothing_seconds: float = .05


@dataclass(frozen=True)
class DodgeEvent:
    side: str
    timestamp: float
    cycle: int


@dataclass(frozen=True)
class DodgeStatus:
    state: str
    offset: float
    calibration: float
    counts: dict
    tracked: bool


class DodgeDetector:
    def __init__(self, config=None):
        self.config = config or DodgeConfig()
        self.state = "CALIBRATING"
        self.samples = deque()
        self.baseline = None
        self.offset = 0.0
        self.counts = {"left": 0, "right": 0}
        self.last_call = self.last_valid = None
        self.candidate = None
        self.candidate_since = self.center_since = None
        self.tracked = False
        self.cycle = 0

    def snapshot(self):
        progress = 1.0 if self.baseline else 0.0
        if self.samples and not self.baseline:
            progress = min(1, (self.samples[-1][0] - self.samples[0][0]) / self.config.calibration_seconds)
        return DodgeStatus(self.state, self.offset, progress, dict(self.counts), self.tracked)

    def _lost(self):
        self.state = "WAIT_CENTER" if self.baseline else "CALIBRATING"
        self.samples.clear()
        self.candidate = self.candidate_since = self.center_since = None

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
            values = [value for _, value in self.samples]
            scale = median(value.shoulder_width for value in values)
            if (max(v.x for v in values) - min(v.x for v in values) > scale * .10 or
                    any(v.left_sign != values[0].left_sign for v in values)):
                self.samples.clear()
                self.samples.append((now, observation))
            elif len(values) >= self.config.calibration_samples and now - self.samples[0][0] >= self.config.calibration_seconds:
                self.baseline = HeadObservation(median(v.x for v in values), scale, values[0].left_sign)
                self.samples.clear()
                self.state = "READY"
            return ()
        if observation.left_sign != self.baseline.left_sign:
            self.tracked = False
            self._lost()
            return ()
        raw = (observation.x - self.baseline.x) / self.baseline.shoulder_width * self.baseline.left_sign
        if gap is None or gap > self.config.tracking_gap_seconds:
            self.offset = raw
        else:
            alpha = 1 - math.exp(-gap / self.config.smoothing_seconds)
            self.offset += alpha * (raw - self.offset)
        if self.state in ("LEFT", "RIGHT", "WAIT_CENTER"):
            if abs(self.offset) <= self.config.center_threshold:
                self.center_since = now if self.center_since is None else self.center_since
                if now - self.center_since >= self.config.center_seconds:
                    self.state, self.center_since = "READY", None
            else:
                self.center_since = None
            return ()
        side = "left" if self.offset >= self.config.threshold else "right" if self.offset <= -self.config.threshold else None
        if side != self.candidate:
            self.candidate, self.candidate_since = side, now if side else None
        if side is not None and now - self.candidate_since >= self.config.confirm_seconds:
            self.counts[side] += 1
            self.cycle += 1
            self.state = side.upper()
            self.candidate = self.candidate_since = None
            return (DodgeEvent(side, now, self.cycle),)
        return ()
