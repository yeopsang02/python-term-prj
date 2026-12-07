"""상대의 짧은 회피와 촬영 시각 기준의 판정."""

from collections import deque
from dataclasses import dataclass


EVADE_TELL = .22
EVADE_ACTIVE = .34
EVADE_RECOVER = .24
HITS_BEFORE_EVADE = 3


@dataclass(frozen=True)
class EvadeWindow:
    announced_at: float
    direction: int  # 화면 왼쪽 -1, 오른쪽 +1

    @property
    def starts_at(self):
        return self.announced_at + EVADE_TELL

    @property
    def ends_at(self):
        return self.starts_at + EVADE_ACTIVE

    @property
    def recovery_ends_at(self):
        return self.ends_at + EVADE_RECOVER

    def phase(self, now):
        if self.announced_at <= now < self.starts_at:
            return "tell"
        if self.starts_at <= now < self.ends_at:
            return "dodge"
        if self.ends_at <= now < self.recovery_ends_at:
            return "recover"
        return None


class OpponentEvasion:
    def __init__(self):
        self.windows = deque(maxlen=8)
        self.next_hit_count = HITS_BEFORE_EVADE
        self.direction = -1

    def consider(self, now, idle_until, normal_hits, counter_open):
        if idle_until is None or counter_open or normal_hits < self.next_hit_count or self.phase(now):
            return
        move = EvadeWindow(now, self.direction)
        if move.recovery_ends_at > idle_until:
            return
        self.windows.append(move)
        self.direction *= -1
        self.next_hit_count = normal_hits + HITS_BEFORE_EVADE

    def dodges_at(self, timestamp):
        return any(move.starts_at <= timestamp < move.ends_at for move in self.windows)

    def dodges_between(self, start, end):
        """업데이트 사이에 짧은 회피 구간 전체가 지나가도 놓치지 않는다."""
        return any(move.starts_at <= end and move.ends_at > start for move in self.windows)

    def phase(self, now):
        return self.windows[-1].phase(now) if self.windows else None

    def offset(self, now):
        phase = self.phase(now)
        if phase is None:
            return 0, 0
        move = self.windows[-1]
        if phase == "tell":
            amount = .30 * (now - move.announced_at) / EVADE_TELL
        elif phase == "dodge":
            amount = .30 + .70 * min(1.0, (now - move.starts_at) / .08)
        else:
            amount = 1 - (now - move.ends_at) / EVADE_RECOVER
        return round(72 * amount * move.direction), round(15 * amount)
