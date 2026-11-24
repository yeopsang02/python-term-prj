"""공격 도착 순간의 방향 회피와 가드를 판정한다. 회피 중 가드는 무효다."""

from collections import deque
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class DefenseSample:
    timestamp: float
    tracked: bool
    guarding: bool
    evading: bool = False
    evade_side: str | None = None  # 플레이어 기준 방향. 위빙은 도착하려는 쪽.

    @property
    def active(self):
        return self.guarding


def defense_sample(guard, dodge):
    """동작 완료 이벤트 대신 같은 촬영 시점의 현재 방어 상태를 묶는다."""
    tracked = guard.tracked and dodge.tracked and dodge.calibration >= 1
    evading = tracked and (dodge.state in ("LEFT", "RIGHT") or dodge.weaving) and dodge.active
    side = None
    if evading:
        if dodge.weaving and dodge.weave_origin in ("left", "right"):
            side = "right" if dodge.weave_origin == "left" else "left"
        elif dodge.state in ("LEFT", "RIGHT"):
            side = dodge.state.lower()
    return DefenseSample(guard.timestamp, tracked, tracked and guard.active, evading, side)


@dataclass(frozen=True)
class DefenseResult:
    attack: int
    impact_at: float
    blocked: bool
    damage: int
    hp: int
    evaded: bool = False
    evade_side: str | None = None
    required_side: str | None = None
    wrong_direction: bool = False

    @property
    def outcome(self):
        return "dodged" if self.evaded else "blocked" if self.blocked else "hit"


class DefensePractice:
    cooldown = 2.0
    windup = 1.0
    history_age = .20
    result_wait = .35

    def __init__(self):
        self.enabled = True
        self.armed = False
        self.started_at = None
        self.hp = 100
        self.blocks = self.hits = self.attack = 0
        self.evades = 0
        self.phase = "WAIT"
        self.next_at = self.impact_at = self.result_until = None
        self.samples = deque(maxlen=180)
        self.last_result = None

    @property
    def attack_kind(self):
        return "jab" if self.attack % 2 else "cross"

    @property
    def attack_side(self):
        # 상대 복서는 정통 자세. 플레이어의 사우스포 입력 매핑과 별개다.
        return "left" if self.attack_kind == "jab" else "right"

    @property
    def required_evade_side(self):
        # 마주 보는 상대의 실제 왼손은 플레이어 화면 오른쪽에 있다.
        return "right" if self.attack_side == "left" else "left"

    def observe(self, sample):
        if not math.isfinite(sample.timestamp):
            return
        if self.samples and sample.timestamp <= self.samples[-1].timestamp:
            return
        self.samples.append(sample)
        # 추적이 끊긴 구간을 가드 유지로 이어 붙이지 않는다.
        if not sample.tracked:
            self.cancel()

    def cancel(self):
        self.phase = "WAIT" if self.hp > 0 else "OVER"
        self.next_at = self.impact_at = self.result_until = None

    def toggle(self):
        self.enabled = not self.enabled
        self.cancel()

    def start(self, now):
        if not self.armed and self.hp > 0:
            self.armed = True
            self.started_at = now
            self.next_at = now + self.cooldown

    def update(self, now):
        if not math.isfinite(now):
            raise ValueError("timestamp must be finite")
        latest = self.samples[-1] if self.samples else None
        if not self.enabled or latest is None or not latest.tracked or now - latest.timestamp > .5:
            self.cancel()
            return None
        if self.hp <= 0:
            self.phase = "OVER"
            return None
        if not self.armed:
            return None
        if self.phase == "WAIT":
            if self.next_at is None:
                self.next_at = now + self.cooldown
            elif now >= self.next_at:
                self.phase, self.impact_at = "WINDUP", now + self.windup
                self.attack += 1
        elif self.phase == "WINDUP" and now >= self.impact_at:
            # 공격 시점 뒤의 프레임은 처리 완료를 확인하는 용도다.
            # 가드·회피 모두 공격 시점까지 촬영된 마지막 프레임만 사용한다.
            if latest.timestamp < self.impact_at:
                if now - self.impact_at > self.result_wait:
                    self.cancel()
                return None
            sample = next((s for s in reversed(self.samples) if s.timestamp <= self.impact_at), None)
            if sample is None or not sample.tracked or self.impact_at - sample.timestamp > self.history_age:
                self.cancel()
                return None
            attempting = bool(getattr(sample, "evading", False))
            side = getattr(sample, "evade_side", None)
            evaded = attempting and side == self.required_evade_side
            wrong_direction = attempting and not evaded
            # 회피 중 가드는 무효다. 잘못된 방향이면 가드와 겹쳐도 피격된다.
            blocked = sample.active and not attempting
            damage = 0 if evaded or blocked else 10
            self.hp = max(0, self.hp - damage)
            self.blocks += int(blocked)
            self.evades += int(evaded)
            self.hits += int(damage > 0)
            self.last_result = DefenseResult(self.attack, self.impact_at, blocked, damage, self.hp,
                                             evaded, side if attempting else None,
                                             self.required_evade_side, wrong_direction)
            self.phase = "RESULT" if self.hp else "OVER"
            self.result_until = now + .8
            return self.last_result
        elif self.phase == "RESULT" and now >= self.result_until:
            self.cancel()
        return None
