"""머리 위치로 낮은 좌우 더킹과 중앙을 통과하는 위빙을 판단한다."""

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
    frame_height: float | None = None

    def valid(self):
        return (all(math.isfinite(v) for v in (self.x, self.y, self.shoulder_width))
                and self.shoulder_width >= 20 and self.left_sign in (-1, 1)
                and (self.frame_height is None or math.isfinite(self.frame_height) and self.frame_height > 0))


def head_observation(pose, width, height):
    if len(pose) < 25 or not all(pose_point_valid(pose[i]) for i in (11, 12)):
        return None
    shoulder_width = math.hypot((pose[11].x - pose[12].x) * width, (pose[11].y - pose[12].y) * height)
    if shoulder_width < 20 or abs(pose[11].x - pose[12].x) * width < 15:
        return None
    if all(pose_point_valid(pose[i]) for i in (7, 8)):
        x, y = (pose[7].x + pose[8].x) / 2, (pose[7].y + pose[8].y) / 2
    elif pose_point_valid(pose[0]):
        x, y = pose[0].x, pose[0].y
    else:
        return None
    return HeadObservation(x * width, shoulder_width, 1 if pose[11].x > pose[12].x else -1, y * height, height)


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
    duck_drop: float = .12
    weave_edge: float = .22
    weave_entry: float = .12
    weave_confirm_seconds: float = .03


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
    duck_line_y: float | None = None
    attack_blocked: bool = False


class DodgeDetector:
    def __init__(self, config=None):
        self.config = config or DodgeConfig()
        self.state = "CALIBRATING"
        self.samples = deque()
        self.baseline = None
        self.frame_height = None
        self.offset = self.vertical = 0.0
        self.counts = {"left": 0, "right": 0}
        self.last_call = self.last_valid = None
        self.tracked = False
        self.cycle, self.last_event = 0, None
        self.candidate = self.candidate_since = self.center_since = None
        self.last_counted_side = None
        self.ducking = False
        self.duck_up_since = None
        self.attack_blocked = False
        self.previous_head_offset = None
        self.weaves = {"left_to_right": 0, "right_to_left": 0}
        self._clear_weave()

    def _clear_weave(self):
        self.weaving = False
        self.weave_origin = self.weave_origin_at = self.weave_origin_x = None
        self.weave_started = self.weave_low_since = None
        self.weave_crossed = False
        self.weave_candidate = self.weave_candidate_since = None

    @property
    def motions(self):
        return {"side_left": self.counts["left"], "side_right": self.counts["right"],
                "weave_left_to_right": self.weaves["left_to_right"],
                "weave_right_to_left": self.weaves["right_to_left"]}

    @property
    def duck_line_y(self):
        if self.baseline is None:
            return None
        lowered_y = self.baseline.y + self.config.duck_drop * self.baseline.shoulder_width
        return max(lowered_y, self.frame_height / 3) if self.frame_height is not None else lowered_y

    def snapshot(self):
        progress = 1.0 if self.baseline else 0.0
        if self.samples and not self.baseline:
            progress = min(1, (self.samples[-1][0] - self.samples[0][0]) / self.config.calibration_seconds)
        active = self.tracked and (self.weaving or self.ducking)
        base = self.baseline
        return DodgeStatus(self.state, self.offset, progress, dict(self.counts), self.tracked,
                           self.vertical, active, self.motions, self.last_event,
                           self.config.threshold, self.config.center_threshold,
                           base.x if base else None, base.y if base else 0,
                           base.shoulder_width if base else 0, base.left_sign if base else 1,
                           self.weaving, self.weave_origin, self.config.weave_drop, self.duck_line_y,
                           self.attack_blocked)

    def update(self, now, observation, *, guarding=False):
        if not math.isfinite(now):
            raise ValueError("timestamp must be finite")
        if self.last_call is not None and now <= self.last_call:
            return ()
        self.last_call = now
        if observation is None or not observation.valid():
            self.previous_head_offset = None
            self.attack_blocked = (self.attack_blocked and self.last_valid is not None
                                   and now - self.last_valid <= .15)
            self._clear_weave()
            self.ducking, self.duck_up_since = False, None
            self.tracked = False
            self.candidate = self.candidate_since = self.center_since = None
            self.samples.clear()
            self.state = "TRACKING_LOST" if self.baseline else "CALIBRATING"
            return ()
        gap = None if self.last_valid is None else now - self.last_valid
        discontinuity = gap is not None and gap > self.config.tracking_gap_seconds
        if discontinuity:
            self._clear_weave()
            self.duck_up_since = None
            self.candidate = self.candidate_since = self.center_since = None
            self.samples.clear()
            self.state = "CENTER" if self.baseline else "CALIBRATING"
        self.tracked, self.last_valid = True, now
        self.frame_height = observation.frame_height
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
            self.ducking, self.duck_up_since = False, None
            self.attack_blocked = False
            self.previous_head_offset = None
            self.tracked = False
            self.state = "TRACKING_LOST"
            self.candidate = self.candidate_since = self.center_since = None
            return ()
        raw_x = (observation.x - self.baseline.x) / self.baseline.shoulder_width * self.baseline.left_sign
        raw_y = (observation.y - self.baseline.y) / self.baseline.shoulder_width
        alpha = 1 if gap is None or discontinuity else 1 - math.exp(-gap / self.config.smoothing_seconds)
        self.offset += alpha * (raw_x - self.offset)
        self.vertical += alpha * (raw_y - self.vertical)
        self._update_position(now, raw_x)
        weave_events = self._update_weave(now, raw_x, raw_y)
        duck_events = self._update_duck(now, raw_y)
        # 손의 보이는 각도가 바뀌는 회피 준비 구간부터 새 펀치만 제한한다.
        lowered_to_side = raw_y >= .08 and (abs(raw_x) >= self.config.weave_entry or self.weave_origin is not None)
        guarded_shift = False
        if guarding and self.previous_head_offset is not None and gap is not None and not discontinuity:
            previous_x, previous_y = self.previous_head_offset
            moved = math.hypot(raw_x - previous_x, raw_y - previous_y)
            near_evasion = max(abs(raw_x), abs(previous_x)) >= .08 or max(raw_y, previous_y) >= .06
            guarded_shift = near_evasion and moved >= max(.035, .75 * gap)
        self.previous_head_offset = raw_x, raw_y
        # 가드 중 이동은 공격만 억제한다. 실제 회피에 필요한 위치와 깊이는 위에서 판단한다.
        self.attack_blocked = self.weaving or self.ducking or lowered_to_side or (
            guarding and raw_y >= .08 or guarded_shift)
        return duck_events + weave_events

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
            return
        self.center_since = None
        if side != self.candidate:
            self.candidate, self.candidate_since = side, now
            self.state = "CENTER"
        if now - self.candidate_since < self.config.confirm_seconds:
            return
        self.state = side.upper()

    def _update_duck(self, now, raw_y):
        depth = (self.duck_line_y - self.baseline.y) / self.baseline.shoulder_width
        side = self.state.lower() if self.state in ("LEFT", "RIGHT") else None
        # 원본 프레임의 높이 경계는 엄격히 지키고 평활화에는 아주 작은 여유만 준다.
        self.ducking = bool(side and not self.weaving and raw_y >= depth and self.vertical >= depth - .003)
        if max(raw_y, self.vertical) <= depth - .025:
            self.duck_up_since = now if self.duck_up_since is None else self.duck_up_since
            if now - self.duck_up_since >= self.config.center_seconds:
                self.last_counted_side = None
        else:
            self.duck_up_since = None
        if not self.ducking:
            return ()
        if self.last_counted_side == side:
            return ()
        self.last_counted_side = side
        self.counts[side] += 1
        self.cycle += 1
        self.last_event = DodgeEvent(side, now, self.cycle, "duck")
        return (self.last_event,)

    def _arm_weave(self, side, now, raw_x):
        self.weave_origin, self.weave_origin_at = side, now
        self.weave_origin_x = raw_x
        self.weave_low_since = None

    def _confirmed_weave_edge(self, now, raw_x):
        edge = self.config.weave_edge
        side = "left" if raw_x >= edge else "right" if raw_x <= -edge else None
        if side != self.weave_candidate:
            self.weave_candidate, self.weave_candidate_since = side, now
        if side and now - self.weave_candidate_since >= self.config.weave_confirm_seconds:
            return side
        return None

    def _update_weave(self, now, raw_x, raw_y):
        self.weaving = False
        confirmed = self._confirmed_weave_edge(now, raw_x)
        upright = max(self.vertical, raw_y) <= self.config.weave_rise
        lowered = raw_y >= self.config.weave_drop and self.vertical >= self.config.weave_hold
        low_hold = min(self.vertical, raw_y) >= self.config.weave_hold

        if self.weave_started is None:
            if confirmed and confirmed != self.weave_origin:
                self._arm_weave(confirmed, now, raw_x)
            elif confirmed:
                self.weave_origin_at = now
                if abs(raw_x) > abs(self.weave_origin_x):
                    self.weave_origin_x = raw_x
            if self.weave_origin is None:
                return ()
            if (now - self.weave_origin_at > self.config.weave_start_window
                    or raw_y <= self.config.weave_hold and abs(raw_x) <= self.config.center_threshold):
                self._clear_weave()
                return ()
            if lowered:
                self.weave_low_since = now if self.weave_low_since is None else self.weave_low_since
            else:
                self.weave_low_since = None

        origin = self.weave_origin
        sign = 1 if origin == "left" else -1
        travel = min((self.weave_origin_x - raw_x) * sign, (self.weave_origin_x - self.offset) * sign)
        if self.weave_started is None:
            if (self.weave_low_since is None or now - self.weave_low_since < self.config.weave_confirm_seconds
                    or travel < .06 or raw_x * sign > self.config.weave_entry):
                return ()
            self.weave_started = now  # 숙인 채 출발점에서 기다린 시간은 통과 시간에 포함하지 않는다.
        elif now - self.weave_started > self.config.weave_seconds:
            self._clear_weave()
            return ()

        destination = "right" if origin == "left" else "left"
        if low_hold and min(self.offset * sign, raw_x * sign) <= 0:
            self.weave_crossed = True
        if confirmed == destination and self.weave_crossed and upright:
            self.weaves[f"{origin}_to_{destination}"] += 1
            self.cycle += 1
            self.last_event = DodgeEvent(destination, now, self.cycle, "weave", origin)
            self._clear_weave()
            self._arm_weave(destination, now, raw_x)
            return (self.last_event,)
        if low_hold:
            self.weaving = travel >= .06
        elif raw_x * sign > -self.config.weave_edge:
            # 반대편 경계에 도착하기 전에 일어나면 연결을 끊는다.
            self._clear_weave()
        return ()
