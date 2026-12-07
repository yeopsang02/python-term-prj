"""양팔의 뻗기·회수를 시간 순서로 판정한다. 카메라/MediaPipe에 의존하지 않는다."""

from collections import deque
from dataclasses import dataclass, replace
import math
from statistics import median
from punch_motion import PunchMotion


PUNCH_KINDS = ("straight", "hook", "uppercut")
ACTIVE_PUNCH_STATES = ("EXTENDING", "EXTENDED", "RETURNING")


def punch_name(side, kind="straight"):
    return ("jab" if side == "right" else "cross") if kind == "straight" else kind


@dataclass(frozen=True)
class ArmObservation:
    angle: float             # 추정된 3D 팔꿈치 각도 (도)
    reach: float             # 어깨-손목 거리 / (위팔+아래팔 길이)
    forward: float           # 어깨 대비 손목의 추정 깊이 / 팔 길이
    hand_scale: float        # 손마디 너비 / 현재 어깨 너비, 손 미검출 시 0
    fist_score: float        # Closed_Fist 점수, 손 미검출 시 0
    attack_band: bool = True
    open_hand: bool = False
    hand_extent: float = 0.0   # 손 전체의 화면상 크기 / 어깨 너비
    arm_tracked: bool = True
    wrist_x: float | None = None  # 몸통 중심 기준, 어깨 너비로 정규화. 양수는 실제 왼쪽.
    wrist_y: float | None = None  # 같은 좌표계의 아래 방향

    @property
    def has_motion(self):
        return self.wrist_x is not None and self.wrist_y is not None and all(
            math.isfinite(value) for value in (self.wrist_x, self.wrist_y))

    def valid(self, allow_preparation=False):
        return (
            all(math.isfinite(value) for value in (
                self.angle, self.reach, self.forward, self.hand_scale, self.fist_score, self.hand_extent
            ))
            and 0 <= self.angle <= 180 and 0 <= self.reach <= 1.01
            and self.hand_scale >= 0 and 0 <= self.fist_score <= 1
            and self.hand_extent >= 0
            and (self.arm_tracked or self.hand_scale > 0 and self.hand_extent > 0)
            and (self.attack_band or allow_preparation and self.has_motion and self.wrist_y <= .9)
        )


@dataclass(frozen=True)
class PunchConfig:
    calibration_seconds: float = 1.0
    calibration_samples: int = 8
    fist_threshold: float = 0.5
    fist_grace_seconds: float = 0.35
    tracking_gap_seconds: float = 0.35
    min_extend_seconds: float = 0.035
    max_cycle_seconds: float = 4.0
    rearm_seconds: float = 0.12
    return_hold_seconds: float = 0.05
    reference_seconds: float = 0.6
    reference_samples: int = 5
    extension_threshold: float = 0.60  # 개인별 끝 자세 변화량 대비 뻗기 인정 비율
    reference_delay_seconds: float = 1.0
    motion_window: float = .55
    hook_travel: float = .24
    upper_drop: float = .14
    upper_rise: float = .30


@dataclass(frozen=True)
class PunchEvent:
    side: str
    phase: str
    timestamp: float
    cycle: int
    kind: str = "straight"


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
    reference_ready: bool = False
    capture_progress: float = 0.0
    reference_mode: str = ""
    prepare_remaining: float = 0.0
    kind: str = "straight"


class ArmPunchDetector:
    """한 팔의 상태와 카운터를 소유한다. 회수가 끝나야 다음 뻗기를 센다."""

    def __init__(self, side: str, config: PunchConfig | None = None):
        if side not in ("left", "right"):
            raise ValueError("side must be left or right")
        self.side, self.config = side, config or PunchConfig()
        self.state = "CALIBRATING"
        self.baseline = None
        self.extension_reference = None
        self.reference_mode = ""
        self.reference_due = None
        self.samples = deque()
        self.reference_samples = deque()
        self.extended = self.completed = self.interrupted = self.cycle = 0
        self.progress = 0.0
        self.observation = None
        self.last_event = ""
        self.last_call = self.last_valid = self.last_fist = None
        self.previous_progress = 0.0
        self.previous_primary = 0.0
        self.started = self.guard_since = self.return_since = None
        self.peak = 0.0
        self.kind = "straight"
        self.motion = PunchMotion(side, self.config)
        self.curve_hit_position = None
        self.curve_peak_score = 0.0
        self.curve_peak_distance = 0.0
        self.guard_anchor_pending = False
        self.last_dodge_at = None
        self.techniques = {kind: 0 for kind in PUNCH_KINDS}

    def snapshot(self):
        calibration = 1.0 if self.baseline else 0.0
        if self.samples and not self.baseline:
            calibration = min(1.0, (self.samples[-1][0] - self.samples[0][0]) / self.config.calibration_seconds)
        capture = 0.0
        if self.reference_samples:
            capture = min(1.0, (self.reference_samples[-1][0] - self.reference_samples[0][0]) / self.config.reference_seconds)
        remaining = 0.0
        if self.reference_due is not None:
            current = self.last_call if self.last_call is not None else self.reference_due - self.config.reference_delay_seconds
            remaining = max(0.0, min(self.config.reference_delay_seconds, self.reference_due - current))
        return ArmStatus(self.state, self.extended, self.completed, self.interrupted,
                         self.progress, calibration, self.observation, self.last_event,
                         self.extension_reference is not None, capture, self.reference_mode, remaining, self.kind)

    def _cancel(self, reason="팔 추적 끊김"):
        if self.state in ("EXTENDING", "EXTENDED", "RETURNING"):
            self.interrupted += 1
            self.last_event = reason
        self.state = ("CALIBRATING" if self.baseline is None else
                      "NEEDS_EXTENSION" if self.extension_reference is None else "WAIT_GUARD")
        self.started = self.guard_since = self.return_since = None
        self.reference_due = None
        self.previous_progress = self.previous_primary = self.progress = self.peak = 0.0
        self.reference_samples.clear()
        self.motion.clear()
        self.kind, self.curve_hit_position = "straight", None
        self.guard_anchor_pending = False

    @staticmethod
    def _median_observation(values):
        tracked = [value for value in values if value.arm_tracked]
        medians = {field: median(getattr(value, field) for value in tracked) if tracked else 0.0
                   for field in ("angle", "reach", "forward")}
        medians["fist_score"] = median(value.fist_score for value in values)
        scales = [value.hand_scale for value in values if value.hand_scale > 0]
        medians["hand_scale"] = median(scales) if scales else 0.0
        extents = [value.hand_extent for value in values if value.hand_extent > 0]
        medians["hand_extent"] = median(extents) if extents else 0.0
        medians["arm_tracked"] = bool(tracked)
        positions = [value for value in values if value.has_motion]
        if positions:
            medians["wrist_x"] = median(value.wrist_x for value in positions)
            medians["wrist_y"] = median(value.wrist_y for value in positions)
        return ArmObservation(**medians)

    def _calibrate(self, now, observation):
        if (not observation.arm_tracked or observation.fist_score < self.config.fist_threshold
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
            self.baseline = self._median_observation(values)
            self.samples.clear()
            self.state = "NEEDS_EXTENSION"
            self.last_event = "가드 보정 완료"
            self.guard_since = now

    def request_extension_reference(self):
        """사용자가 실제로 뻗은 자세를 선언했을 때만 끝 자세 보정을 시작한다."""
        if self.baseline is None:
            self.last_event = "먼저 주먹 가드 보정을 완료하세요"
            return False
        self._cancel("뻗은 자세 보정 시작")
        self.extension_reference = None
        self.reference_mode = ""
        self.reference_samples.clear()
        self.state = "CAPTURING_EXTENSION"
        self.last_event = "뻗은 자세를 그대로 유지하세요"
        return True

    def prepare_extension_reference(self, requested_at):
        """키 입력 시각부터 준비 시간을 주고 이후 촬영된 자세만 보정한다."""
        if not math.isfinite(requested_at):
            raise ValueError("timestamp must be finite")
        if not self.request_extension_reference():
            return False
        self.reference_due = requested_at + self.config.reference_delay_seconds
        self.state = "PREPARING_EXTENSION"
        self.last_event = "1초 뒤 보정 시작. 팔을 앞으로 뻗으세요"
        return True

    def _capture_reference(self, now, observation):
        self.reference_samples.append((now, observation))
        while now - self.reference_samples[0][0] > self.config.reference_seconds + 0.3:
            self.reference_samples.popleft()
        values = [value for _, value in self.reference_samples]
        candidate = self._median_observation(values)
        approach = self._approach_reference_valid(candidate)
        if approach:
            unstable = (max(v.hand_scale for v in values) - min(v.hand_scale for v in values) > candidate.hand_scale * .4
                        or max(v.hand_extent for v in values) - min(v.hand_extent for v in values) > candidate.hand_extent * .4)
        else:
            unstable = (max(v.angle for v in values) - min(v.angle for v in values) > 22
                        or max(v.reach for v in values) - min(v.reach for v in values) > 0.12)
        if unstable:
            self.reference_samples.clear()
            self.reference_samples.append((now, observation))
            return
        if (len(values) < self.config.reference_samples
                or now - self.reference_samples[0][0] < self.config.reference_seconds):
            return
        reference = candidate
        self.reference_samples.clear()
        arm_reference = reference.arm_tracked and (reference.angle - self.baseline.angle >= 12
                                                  or reference.reach - self.baseline.reach >= .04)
        if not arm_reference and not approach:
            self.last_event = "가드와 차이가 작습니다. 팔을 더 뻗어 유지하세요"
            return
        self.extension_reference = reference
        self.reference_mode = "HAND_APPROACH" if approach else "ARM_RANGE"
        self.state, self.last_event = "WAIT_GUARD", "뻗기 보정 완료. 가드로 회수하세요"
        self.guard_anchor_pending = True
        self.guard_since = None
        self.previous_progress = self.previous_primary = 0.0

    def _approach_reference_valid(self, reference):
        base = self.baseline
        return (base.hand_scale > 0 and base.hand_extent > 0
                and reference.hand_scale >= base.hand_scale * 1.6
                and reference.hand_scale - base.hand_scale >= .06
                and reference.hand_extent >= base.hand_extent * 1.3
                and reference.hand_extent - base.hand_extent >= .08)

    def _approach_scores(self, observation):
        base, reference = self.baseline, self.extension_reference
        return tuple(max(0.0, min(1.5, (getattr(observation, field) - getattr(base, field)) /
                                  (getattr(reference, field) - getattr(base, field))))
                     for field in ("hand_scale", "hand_extent"))

    def _reference_scores(self, observation):
        """개인별 가드=0, 직접 보정한 뻗은 자세=1로 각 특징을 정규화한다."""
        base, reference = self.baseline, self.extension_reference
        if self.reference_mode == "HAND_APPROACH":
            values = self._approach_scores(observation)
            return sum(values) / 2, sum(values) / 2
        components = []
        for field, minimum, weight, primary in (
            ("reach", 0.04, 0.45, True), ("angle", 12, 0.35, True),
            ("forward", 0.12, 0.10, False), ("hand_scale", 0.0, 0.10, False),
        ):
            span = getattr(reference, field) - getattr(base, field)
            if field == "hand_scale":
                if observation.hand_scale <= 0 or reference.hand_scale <= 0 or base.hand_scale <= 0:
                    continue
                if reference.hand_scale / base.hand_scale < 1.25:
                    continue
            elif field == "forward":
                if abs(span) < minimum:
                    continue
            elif span < minimum:
                continue
            if abs(span) < 1e-9:
                continue
            value = max(0.0, min(1.5, (getattr(observation, field) - getattr(base, field)) / span))
            components.append((value, weight, primary))
        primary_components = [(value, weight) for value, weight, primary in components if primary]
        if not primary_components:
            return 0.0, 0.0
        score = sum(value * weight for value, weight, _ in components) / sum(weight for _, weight, _ in components)
        primary_score = sum(value * weight for value, weight in primary_components) / sum(weight for _, weight in primary_components)
        return score, primary_score

    def _score(self, observation):
        return self._reference_scores(observation)[0]

    def update(self, now: float, observation: ArmObservation | None, *, suppress_attack=False, other_arm_active=False):
        if not math.isfinite(now):
            raise ValueError("timestamp must be finite")
        if self.last_call is not None and now <= self.last_call:
            return ()  # 같은 영상 프레임을 UI가 다시 읽어도 처리하지 않는다.
        self.last_call = now
        if suppress_attack:
            self.last_dodge_at = now
        suppress_attack = suppress_attack or other_arm_active
        if suppress_attack:
            self.motion.clear()
            if self.state == "EXTENDING":
                self._cancel("회피 중 새 공격 취소")
        if self.state == "PREPARING_EXTENSION":
            self.observation = observation if observation is not None and observation.valid() else None
            if now < self.reference_due:
                return ()  # 준비 중 이동이나 손 추적 누락은 보정에 섞지 않는다.
            self.reference_due = None
            self.state, self.last_event = "CAPTURING_EXTENSION", "보정 시작. 뻗은 자세를 유지하세요"
            self.last_valid = self.last_fist = None
        missing_mode_input = observation is not None and self.extension_reference is not None and (
            self.reference_mode == "HAND_APPROACH" and (observation.hand_scale <= 0 or observation.hand_extent <= 0)
            or self.reference_mode == "ARM_RANGE" and not observation.arm_tracked)
        allow_preparation = self.baseline is not None and self.extension_reference is not None
        motion_valid = observation is not None and observation.valid(allow_preparation) and observation.has_motion
        if observation is not None and observation.open_hand:
            self.motion.clear()
        elif motion_valid and not suppress_attack:
            self.motion.observe(now, observation)
        curve_fist = (observation is not None and not observation.open_hand and self.last_fist is not None
                      and now - self.last_fist <= self.config.motion_window + .10)
        if missing_mode_input and motion_valid and allow_preparation and not observation.open_hand:
            if self.kind != "straight" and self.state in ("EXTENDED", "RETURNING"):
                self.observation, self.last_valid = observation, now
                near_guard = (abs(observation.wrist_x - self.baseline.wrist_x) <= .30
                              and abs(observation.wrist_y - self.baseline.wrist_y) <= .30)
                return self._update_curve_return(now, observation, 0, near_guard, curve_fist,
                                                 depth_available=False, suppress_attack=suppress_attack)
            if not suppress_attack and self.state in ("READY", "EXTENDING"):
                decision = self.motion.decide(now, observation, self.baseline, curve_fist, self.extension_reference)
                if decision.kind:
                    self.observation, self.last_valid = observation, now
                    return self._accept_curve(now, observation, 0, decision.kind)
                if decision.pending:
                    self.observation = observation
                    return ()  # 최근 주먹 확인이 유효한 짧은 곡선 준비는 손목으로 이어 본다.
        if observation is None or not observation.valid(allow_preparation) or missing_mode_input:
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

        if self.state == "CAPTURING_EXTENSION":
            self._capture_reference(now, observation)
            return ()
        if self.state == "NEEDS_EXTENSION":
            return ()

        score = self._score(observation)
        primary = self._reference_scores(observation)[1]
        speed = (primary - self.previous_primary) / gap if gap and gap <= self.config.tracking_gap_seconds else 0.0
        self.previous_progress, self.progress = score, score
        self.previous_primary = primary
        at_guard = (max(self._approach_scores(observation)) <= .30
                    if self.reference_mode == "HAND_APPROACH" else primary <= .25 and score <= .35)
        if observation.has_motion and self.baseline.has_motion:
            at_guard = at_guard and abs(observation.wrist_x - self.baseline.wrist_x) <= .30 and abs(observation.wrist_y - self.baseline.wrist_y) <= .30
        fist_recent = (not observation.open_hand and self.last_fist is not None
                       and now - self.last_fist <= self.config.fist_grace_seconds)
        if self.started is not None and now - self.started > self.config.max_cycle_seconds:
            self._cancel("동작 시간 초과")
            return ()
        if observation.open_hand and self.state in ("EXTENDING", "EXTENDED", "RETURNING"):
            self._cancel("손바닥 인식으로 중단")
            return ()

        if self.state == "WAIT_GUARD":
            if at_guard and fist_recent and (not suppress_attack or not self.guard_anchor_pending):
                self.guard_since = now if self.guard_since is None else self.guard_since
                after_dodge = (not self.guard_anchor_pending and self.last_dodge_at is not None
                               and now - self.last_dodge_at <= self.config.tracking_gap_seconds)
                if after_dodge or now - self.guard_since >= self.config.rearm_seconds:
                    self.state = "READY"
                    if self.guard_anchor_pending and observation.has_motion:
                        # 끝 자세 보정 후 실제로 돌아온 가드를 곡선의 출발점으로 쓴다.
                        # 직선 보정 수치는 유지하며, 준비 중에는 기준을 따라 움직이지 않는다.
                        self.baseline = replace(self.baseline, wrist_x=observation.wrist_x,
                                                wrist_y=observation.wrist_y)
                    self.guard_anchor_pending = False
                    self.motion.clear()
                    if not suppress_attack:
                        self.motion.observe(now, observation)
            else:
                self.guard_since = None
            return ()

        if self.kind != "straight" and self.state in ("EXTENDED", "RETURNING"):
            return self._update_curve_return(now, observation, score, at_guard, fist_recent,
                                             suppress_attack=suppress_attack)

        if suppress_attack and self.state == "READY":
            if not at_guard:
                self.state, self.guard_since, self.progress = "WAIT_GUARD", None, 0.0
            return ()

        curve_fist = not observation.open_hand and self.last_fist is not None and now - self.last_fist <= self.config.motion_window + .10
        decision = self.motion.decide(now, observation, self.baseline, curve_fist, self.extension_reference)
        if self.state in ("READY", "EXTENDING") and decision.kind:
            return self._accept_curve(now, observation, score, decision.kind)

        if self.state == "READY":
            starts = primary >= 0.20 and score >= 0.22 and speed > 0.15
            if fist_recent and starts and observation.attack_band:
                self.kind = "straight"
                self.state, self.peak = "EXTENDING", score
                self.started = now - min(gap or 0.0, 0.12)
                self.cycle += 1
            else:
                return ()

        if self.state == "EXTENDING":
            # 가드에서 확인한 주먹을 이 동작에 유지한다. 정면으로 뻗을 때의
            # 일시적인 손 분류 실패만으로 취소하지 않는다. 명확한 손바닥/추적 단절은 위에서 취소한다.
            self.peak = max(self.peak, score)
            threshold = self.config.extension_threshold
            at_extension = (min(self._approach_scores(observation)) >= threshold
                            if self.reference_mode == "HAND_APPROACH" else primary >= threshold and score >= threshold)
            if now - self.started >= self.config.min_extend_seconds and at_extension and observation.attack_band and not decision.pending:
                self.state = "EXTENDED"
                self.extended += 1
                self.techniques["straight"] += 1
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
                    # 가드 복귀를 이미 연속 확인했다. 주먹도 유효하면 추가 가드
                    # 대기 없이 다음 뻗기를 받는다. 추적 복구·미확인 주먹은 별도 대기한다.
                    self.state = "READY" if fist_recent else "WAIT_GUARD"
                    self.last_event = "회수 완료"
                    self.started = self.return_since = None
                    self.guard_since = now
                    self.motion.clear()
                    if not suppress_attack:
                        self.motion.observe(now, observation)
                    return (PunchEvent(self.side, "returned", now, self.cycle),)
            else:
                self.return_since = None
        return ()

    def _accept_curve(self, now, observation, score, kind):
        if self.state == "READY":
            self.cycle += 1
            self.started = now
        self.kind = kind
        self.state, self.progress = "EXTENDED", 1.0
        self.extended += 1
        self.techniques[kind] += 1
        self.curve_hit_position = (observation.wrist_x, observation.wrist_y)
        self.curve_peak_score = score
        self.curve_peak_distance = math.hypot(observation.wrist_x - self.baseline.wrist_x,
                                             observation.wrist_y - self.baseline.wrist_y)
        self.last_event = "훅 인식" if kind == "hook" else "어퍼컷 인식"
        return (PunchEvent(self.side, "extended", now, self.cycle, kind),)

    def _update_curve_return(self, now, observation, score, at_guard, fist_recent, depth_available=True,
                             suppress_attack=False):
        if self.started is not None and now - self.started > self.config.max_cycle_seconds:
            self._cancel("동작 시간 초과")
            return ()
        if not observation.has_motion:
            return ()
        x, y = observation.wrist_x, observation.wrist_y
        distance = math.hypot(x - self.baseline.wrist_x, y - self.baseline.wrist_y)
        self.curve_peak_distance = max(self.curve_peak_distance, distance)
        peak_distance = max(.12, self.curve_peak_distance)
        self.progress = min(1.0, distance / peak_distance)
        self.curve_peak_score = max(self.curve_peak_score, score)
        retreated = (distance <= self.curve_peak_distance - .06
                     or depth_available and score <= self.curve_peak_score - .18)
        if self.state == "EXTENDED" and retreated:
            self.state = "RETURNING"
        if self.state == "RETURNING" and at_guard:
            self.return_since = now if self.return_since is None else self.return_since
            if now - self.return_since >= self.config.return_hold_seconds:
                self.completed += 1
                self.state, self.last_event = ("READY" if fist_recent else "WAIT_GUARD"), "회수 완료"
                self.started = self.return_since = None
                self.guard_since, self.progress = now, 0.0
                self.motion.clear()
                if not suppress_attack:
                    self.motion.observe(now, observation)
                return (PunchEvent(self.side, "returned", now, self.cycle, self.kind),)
        else:
            self.return_since = None
        return ()


class BilateralPunchDetector:
    def __init__(self, config: PunchConfig | None = None):
        self.arms = {side: ArmPunchDetector(side, config) for side in ("left", "right")}

    def _priority(self, side, observation):
        arm = self.arms[side]
        if arm.state != "READY" or observation is None or not observation.valid(allow_preparation=True):
            return -1.0
        reach = arm._score(observation)
        wrist_travel = 0.0
        if observation.has_motion and arm.baseline.has_motion:
            wrist_travel = math.hypot(observation.wrist_x - arm.baseline.wrist_x,
                                     observation.wrist_y - arm.baseline.wrist_y)
        return max(reach, wrist_travel)

    def update(self, now, observations, *, suppress_attack=False):
        active = next((side for side, arm in self.arms.items() if arm.state in ACTIVE_PUNCH_STATES), None)
        if active is None:
            # 같은 프레임에서는 보정된 가드에서 더 많이 움직인 손을 우선한다.
            # 점수가 정확히 같으면 사우스포의 앞손인 오른손부터 본다.
            order = sorted(("right", "left"), key=lambda side: self._priority(side, observations.get(side)), reverse=True)
        else:
            order = (active, "right" if active == "left" else "left")

        events = []
        occupied = False
        for side in order:
            arm = self.arms[side]
            events.extend(arm.update(now, observations.get(side), suppress_attack=suppress_attack, other_arm_active=occupied))
            occupied = arm.state in ACTIVE_PUNCH_STATES
        return tuple(events)

    def snapshot(self):
        return {side: detector.snapshot() for side, detector in self.arms.items()}
