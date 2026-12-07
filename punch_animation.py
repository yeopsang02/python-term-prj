"""인식 신호로 시작하는 양손 독립 펀치 클립. 검출·타격 판정은 변경하지 않는다."""

from dataclasses import dataclass


def smooth(value):
    value = max(0., min(1., value))
    return value ** 3 * (10 + value * (-15 + 6 * value))


@dataclass(frozen=True)
class PunchTiming:
    load: float
    strike: float
    contact: float
    recovery: float
    preparation: float

    @property
    def duration(self):
        return self.load + self.strike + self.contact + self.recovery


PUNCH_TIMINGS = {
    "jab": PunchTiming(.025, .095, .018, .23, .12),
    "cross": PunchTiming(.035, .115, .022, .27, .24),
    "hook": PunchTiming(.055, .135, .025, .31, .75),
    "uppercut": PunchTiming(.060, .125, .025, .30, .80),
}


@dataclass(frozen=True)
class PunchPose:
    kind: str = "straight"
    extension: float = 0.
    preparation: float = 0.
    recovering: float = 0.
    active: bool = False
    previous_kind: str | None = None
    kind_blend: float = 1.


class PresetPunch:
    def __init__(self, side):
        self.side = side
        self.started_at = None
        self.kind = "straight"
        self.latched = False
        self.confirmed = False
        self.initial = PunchPose()
        self.custom_timing = None

    @property
    def timing(self):
        if self.custom_timing is not None:
            return self.custom_timing
        name = ("jab" if self.side == "right" else "cross") if self.kind == "straight" else self.kind
        return PUNCH_TIMINGS.get(name, PUNCH_TIMINGS["jab"])

    def start(self, now, kind, *, timing=None):
        self.initial = self.sample(now)
        self.started_at, self.kind, self.confirmed = now, kind, False
        self.custom_timing = timing

    def confirm(self, now, kind, *, timing=None):
        # 한 프레임의 판정과 상태 갱신이 같은 클립을 두 번 시작하지 않게 한다.
        if self.started_at is None or self.confirmed or not self.latched or self.kind != kind:
            self.start(now, kind, timing=timing)
        self.confirmed = True
        self.latched = True
        return self.started_at + self.timing.load + self.timing.strike

    def update(self, now, status):
        state = status.state
        # 종류가 확정된 뻗기 신호를 사용한다. 준비 중인 직선을 뒤늦게 훅으로 바꾸지 않는다.
        if state == "EXTENDED":
            if not self.latched:
                self.start(now, getattr(status, "kind", "straight"))
            self.latched = True
        elif state not in ("RETURNING", "EXTENDING"):
            self.latched = False
            self.confirmed = False
        return self.sample(now)

    def sample(self, now):
        if self.started_at is None:
            return PunchPose()
        age, timing = now - self.started_at, self.timing
        if age < 0 or age >= timing.duration:
            return PunchPose(self.kind)
        if age < timing.load:
            blend = smooth(age / timing.load)
            return PunchPose(self.kind, self.initial.extension * (1 - blend),
                             self.initial.preparation * (1 - blend) + timing.preparation * blend,
                             self.initial.recovering * (1 - blend), True, self.initial.kind, blend)
        age -= timing.load
        if age < timing.strike:
            amount = smooth(age / timing.strike)
            return PunchPose(self.kind, amount, timing.preparation * (1 - amount), active=True)
        age -= timing.strike
        if age < timing.contact:
            return PunchPose(self.kind, 1., active=True)
        age -= timing.contact
        return PunchPose(self.kind, 1 - smooth(age / timing.recovery), recovering=True, active=True)
