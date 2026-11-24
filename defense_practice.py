"""공격 도착 순간의 가드만으로 방어/피해를 결정한다. 패링 판정은 없다."""

from collections import deque
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class DefenseResult:
    attack: int
    impact_at: float
    blocked: bool
    damage: int
    hp: int


class DefensePractice:
    cooldown = 3.0
    windup = 1.0
    history_age = .20
    result_wait = .35

    def __init__(self):
        self.enabled = True
        self.armed = False
        self.hp = 100
        self.blocks = self.hits = self.attack = 0
        self.phase = "WAIT"
        self.next_at = self.impact_at = self.result_until = None
        self.samples = deque(maxlen=180)
        self.last_result = None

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
            if not latest.active:
                return None
            self.armed = True
        if self.phase == "WAIT":
            if self.next_at is None:
                self.next_at = now + self.cooldown
            elif now >= self.next_at:
                self.phase, self.impact_at = "WINDUP", now + self.windup
                self.attack += 1
        elif self.phase == "WINDUP" and now >= self.impact_at:
            # 공격 시점 뒤의 프레임은 처리 완료를 확인하는 용도다.
            # 가드 여부에는 공격 시점까지 촬영된 마지막 프레임만 사용한다.
            if latest.timestamp < self.impact_at:
                if now - self.impact_at > self.result_wait:
                    self.cancel()
                return None
            sample = next((s for s in reversed(self.samples) if s.timestamp <= self.impact_at), None)
            if sample is None or not sample.tracked or self.impact_at - sample.timestamp > self.history_age:
                self.cancel()
                return None
            blocked = sample.active
            damage = 0 if blocked else 10
            self.hp = max(0, self.hp - damage)
            self.blocks += int(blocked)
            self.hits += int(not blocked)
            self.last_result = DefenseResult(self.attack, self.impact_at, blocked, damage, self.hp)
            self.phase = "RESULT" if self.hp else "OVER"
            self.result_until = now + .8
            return self.last_result
        elif self.phase == "RESULT" and now >= self.result_until:
            self.cancel()
        return None
