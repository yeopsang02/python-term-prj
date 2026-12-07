"""회피로 충전하고 왼손 브이로 발동하는 자동 3연타."""

from dataclasses import dataclass
import math

from punch_animation import PunchTiming


REQUIRED_EVADES = 4
GESTURE_HOLD_SECONDS = .25
GESTURE_MAX_GAP = .5
V_SIGN_MIN_CONFIDENCE = .60
COMBO = (("left", "uppercut"), ("right", "hook"), ("left", "straight"))
SPECIAL_INTRO_SECONDS = .85
SPECIAL_TIMINGS = {
    "uppercut": PunchTiming(.16, .42, .12, .40, .80),
    "hook": PunchTiming(.14, .46, .12, .42, .75),
    "straight": PunchTiming(.14, .50, .20, .42, .24),
}


@dataclass(frozen=True)
class SpecialAction:
    phase: str
    side: str
    kind: str


def left_v_sign(hands):
    hand = hands.get("left")
    return (hand is not None and hand.gesture == "Victory"
            and math.isfinite(hand.confidence) and hand.confidence >= V_SIGN_MIN_CONFIDENCE)


class SpecialMove:
    def __init__(self):
        self.charge = 0
        self.uses = 0
        self.last_defense_at = float("-inf")
        self.gesture_since = self.last_sample_at = None
        self.started_at = None
        self.windows = []
        self.step = 0
        self.launched_at = None
        self.contacted = False

    @property
    def ready(self):
        return self.charge >= REQUIRED_EVADES and not self.active

    @property
    def active(self):
        return self.started_at is not None

    @property
    def timing(self):
        _, kind = COMBO[self.step]
        return SPECIAL_TIMINGS[kind]

    def record_defense(self, result):
        if result.impact_at <= self.last_defense_at:
            return
        self.last_defense_at = result.impact_at
        if result.evaded:
            self.charge = min(REQUIRED_EVADES, self.charge + 1)

    def observe_trigger(self, captured_at, detected, now, *, running):
        """렌더 프레임 수가 아닌 새 촬영 시각으로 유지 시간을 센다."""
        if (not running or not self.ready or not detected
                or not all(math.isfinite(t) for t in (captured_at, now))
                or not 0 <= now - captured_at <= GESTURE_MAX_GAP):
            self.gesture_since = self.last_sample_at = None
            return False
        if self.last_sample_at is not None and captured_at <= self.last_sample_at:
            return False
        if self.last_sample_at is None or captured_at - self.last_sample_at > GESTURE_MAX_GAP:
            self.gesture_since = captured_at
        self.last_sample_at = captured_at
        if captured_at - self.gesture_since < GESTURE_HOLD_SECONDS:
            return False
        self.charge = 0
        self.uses += 1
        self.started_at = now
        self.windows.append([now, None])
        self.step, self.launched_at, self.contacted = 0, None, False
        self.gesture_since = self.last_sample_at = None
        return True

    def blocks(self, timestamp):
        return any(start <= timestamp and (end is None or timestamp <= end) for start, end in self.windows)

    def cancel(self, now):
        if self.active:
            self.windows[-1][1] = now
        self.started_at = self.launched_at = None
        self.gesture_since = self.last_sample_at = None

    def advance(self, now, *, running):
        if not running:
            self.cancel(now)
        if not self.active:
            return ()
        if now - self.started_at < SPECIAL_INTRO_SECONDS:
            return ()
        side, kind = COMBO[self.step]
        if self.launched_at is None:
            self.launched_at = now
            return (SpecialAction("launch", side, kind),)
        age = now - self.launched_at
        actions = []
        if not self.contacted and age >= self.timing.load + self.timing.strike:
            self.contacted = True
            return (SpecialAction("contact", side, kind),)
        if age >= self.timing.duration:
            actions.append(SpecialAction("returned", side, kind))
            self.step += 1
            if self.step == len(COMBO):
                self.cancel(now)
            else:
                # 처리 지연 뒤에도 여러 타격을 한 프레임에 몰아 재생하지 않는다.
                self.launched_at, self.contacted = None, False
        return tuple(actions)
