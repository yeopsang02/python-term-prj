"""양팔의 뻗기·회수를 시간 순서로 판정한다. 카메라/MediaPipe에 의존하지 않는다."""

from collections import deque
from dataclasses import dataclass
import math
from statistics import median


@dataclass(frozen=True)
class ArmObservation:
    angle: float             # 추정된 3D 팔꿈치 각도 (도)
    reach: float             # 어깨-손목 거리 / (위팔+아래팔 길이)
    forward: float           # 어깨 대비 손목의 추정 깊이 / 팔 길이
    hand_scale: float        # 손마디 너비 / 현재 어깨 너비, 손 미검출 시 0
    fist_score: float        # Closed_Fist 점수, 손 미검출 시 0
    attack_band: bool = True
    open_hand: bool = False

    def valid(self):
        return (
            all(math.isfinite(value) for value in (
                self.angle, self.reach, self.forward, self.hand_scale, self.fist_score
            ))
            and 0 <= self.angle <= 180 and 0 <= self.reach <= 1.01
            and self.hand_scale >= 0 and 0 <= self.fist_score <= 1
            and self.attack_band
        )


@dataclass(frozen=True)
class PunchConfig:
    calibration_seconds: float = 1.0
    calibration_samples: int = 8
    fist_threshold: float = 0.5
    fist_grace_seconds: float = 0.35
    tracking_gap_seconds: float = 0.35
    min_extend_seconds: float = 0.035
    max_cycle_seconds: float = 2.5
    rearm_seconds: float = 0.12
    return_hold_seconds: float = 0.05


@dataclass(frozen=True)
class PunchEvent:
    side: str
    phase: str
    timestamp: float
    cycle: int


@dataclass(frozen=True)
class ArmStatus:
    state: str
    extended: int
    completed: int
    interrupted: int
    progress: float
    calibration: float
    observation: ArmObservation | None
    last_event: str


class ArmPunchDetector:
    """한 팔의 상태와 카운터를 소유한다. 회수가 끝나야 다음 뻗기를 센다."""

    def __init__(self, side: str, config: PunchConfig | None = None):
        if side not in ("left", "right"):
            raise ValueError("side must be left or right")
        self.side, self.config = side, config or PunchConfig()
        self.state = "CALIBRATING"
        self.baseline = None
        self.samples = deque()
        self.extended = self.completed = self.interrupted = self.cycle = 0
        self.progress = 0.0
        self.observation = None
        self.last_event = ""
        self.last_call = self.last_valid = self.last_fist = None
        self.previous_progress = 0.0
        self.started = self.guard_since = self.return_since = None
        self.peak = 0.0

    def snapshot(self):
        calibration = 1.0 if self.baseline else 0.0
        if self.samples and not self.baseline:
            calibration = min(1.0, (self.samples[-1][0] - self.samples[0][0]) / self.config.calibration_seconds)
        return ArmStatus(self.state, self.extended, self.completed, self.interrupted,
                         self.progress, calibration, self.observation, self.last_event)

    def _cancel(self, reason="팔 추적 끊김"):
        if self.state in ("EXTENDING", "EXTENDED", "RETURNING"):
            self.interrupted += 1
            self.last_event = reason
        self.state = "WAIT_GUARD" if self.baseline else "CALIBRATING"
        self.started = self.guard_since = self.return_since = None
        self.previous_progress = self.progress = self.peak = 0.0

    def _calibrate(self, now, observation):
        if (observation.fist_score < self.config.fist_threshold
                or observation.angle > 145 or observation.hand_scale <= 0):
            self.samples.clear()
            return
        self.samples.append((now, observation))
        while self.samples and now - self.samples[0][0] > self.config.calibration_seconds + 0.25:
            self.samples.popleft()
        values = [sample for _, sample in self.samples]
        if (max(v.reach for v in values) - min(v.reach for v in values) > 0.1
                or max(v.angle for v in values) - min(v.angle for v in values) > 20):
            self.samples.clear()
            self.samples.append((now, observation))
            return
        if (len(values) >= self.config.calibration_samples
                and now - self.samples[0][0] >= self.config.calibration_seconds):
            self.baseline = ArmObservation(*(median(getattr(v, field) for v in values)
                                             for field in ("angle", "reach", "forward", "hand_scale", "fist_score")))
            self.samples.clear()
            self.state, self.last_event = "WAIT_GUARD", "가드 보정 완료"
            self.guard_since = now

    def _score(self, observation):
        base = self.baseline
        clamp = lambda value: max(0.0, min(1.5, value))
        reach = clamp((observation.reach - base.reach) / max(0.1, 0.98 - base.reach))
        angle = clamp((observation.angle - base.angle) / max(30, 165 - base.angle))
        depth = clamp((observation.forward - base.forward) / 0.35)
        growth = clamp((observation.hand_scale / base.hand_scale - 1) / 0.35)
        # 깊이나 손 크기만 변해서는 뻗기 조건을 통과하지 못한다.
        return 0.55 * reach + 0.35 * angle + 0.1 * max(depth, growth)

    def update(self, now: float, observation: ArmObservation | None):
        if not math.isfinite(now):
            raise ValueError("timestamp must be finite")
        if self.last_call is not None and now <= self.last_call:
            return ()  # 같은 영상 프레임을 UI가 다시 읽어도 처리하지 않는다.
        self.last_call = now
        if observation is None or not observation.valid():
            self.observation = None
            if self.last_valid is not None and now - self.last_valid > self.config.tracking_gap_seconds:
                self._cancel()
                self.samples.clear()
            return ()
        self.observation = observation
        gap = None if self.last_valid is None else now - self.last_valid
        if gap is not None and gap > self.config.tracking_gap_seconds:
            self._cancel("영상 간격 초과")
            self.samples.clear()
            self.last_fist = None
        self.last_valid = now
        if observation.fist_score >= self.config.fist_threshold:
            self.last_fist = now
        if self.baseline is None:
            self._calibrate(now, observation)
            return ()

        base = self.baseline
        score = self._score(observation)
        speed = (score - self.previous_progress) / gap if gap and gap <= self.config.tracking_gap_seconds else 0.0
        self.previous_progress, self.progress = score, score
        at_guard = observation.reach <= base.reach + 0.08 and observation.angle <= base.angle + 20
        fist_recent = (not observation.open_hand and self.last_fist is not None
                       and now - self.last_fist <= self.config.fist_grace_seconds)
        if self.started is not None and now - self.started > self.config.max_cycle_seconds:
            self._cancel("동작 시간 초과")
            return ()
        if observation.open_hand and self.state in ("EXTENDING", "EXTENDED", "RETURNING"):
            self._cancel("손바닥 인식으로 중단")
            return ()

        if self.state == "WAIT_GUARD":
            if at_guard and fist_recent:
                self.guard_since = now if self.guard_since is None else self.guard_since
                if now - self.guard_since >= self.config.rearm_seconds:
                    self.state = "READY"
            else:
                self.guard_since = None
            return ()

        if self.state == "READY":
            if (fist_recent and score >= 0.22 and speed > 0.25
                    and observation.reach >= base.reach + 0.035
                    and observation.angle >= base.angle + 8):
                self.state, self.started, self.peak = "EXTENDING", now, score
                self.cycle += 1
            return ()

        if self.state == "EXTENDING":
            # 가드에서 확인한 주먹을 이 동작에 유지한다. 정면으로 뻗을 때의
            # 일시적인 손 분류 실패만으로 취소하지 않는다. 명확한 손바닥/추적 단절은 위에서 취소한다.
            self.peak = max(self.peak, score)
            if (now - self.started >= self.config.min_extend_seconds
                    and score >= 0.65 and observation.reach >= base.reach + 0.12
                    and observation.angle >= max(130, base.angle + 30)):
                self.state = "EXTENDED"
                self.extended += 1
                self.last_event = "뻗기 인식"
                return (PunchEvent(self.side, "extended", now, self.cycle),)
            if at_guard and score < 0.12 and speed < 0:
                self._cancel("뻗기 기준 미달")
            return ()

        if self.state == "EXTENDED":
            self.peak = max(self.peak, score)
            if score <= self.peak - 0.18 and speed < 0:
                self.state = "RETURNING"

        if self.state == "RETURNING":
            if at_guard:
                self.return_since = now if self.return_since is None else self.return_since
                if now - self.return_since >= self.config.return_hold_seconds:
                    self.completed += 1
                    self.state, self.last_event = "WAIT_GUARD", "회수 완료"
                    self.started = self.return_since = None
                    self.guard_since = now
                    return (PunchEvent(self.side, "returned", now, self.cycle),)
            else:
                self.return_since = None
        return ()


class BilateralPunchDetector:
    def __init__(self, config: PunchConfig | None = None):
        self.arms = {side: ArmPunchDetector(side, config) for side in ("left", "right")}

    def update(self, now, observations):
        return tuple(event for side, detector in self.arms.items()
                     for event in detector.update(now, observations.get(side)))

    def snapshot(self):
        return {side: detector.snapshot() for side, detector in self.arms.items()}
