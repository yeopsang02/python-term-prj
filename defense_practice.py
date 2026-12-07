"""상대 공격을 고르고, 도착 순간의 회피 종류·방향과 가드를 판정한다."""

from collections import deque
from dataclasses import dataclass
import math
import random


@dataclass(frozen=True)
class OpponentAttack:
    kind: str
    side: str  # 상대의 실제 손. 상대 왼손은 내 화면 오른쪽.

    @property
    def needs_weave(self):
        return self.kind in ("hook", "uppercut")


OPPONENT_ATTACKS = (
    OpponentAttack("jab", "left"), OpponentAttack("cross", "right"),
    OpponentAttack("hook", "left"), OpponentAttack("hook", "right"),
    OpponentAttack("uppercut", "left"), OpponentAttack("uppercut", "right"),
)


@dataclass(frozen=True)
class DefenseSample:
    timestamp: float
    tracked: bool
    guarding: bool
    evading: bool = False
    evade_side: str | None = None  # 플레이어 기준 방향. 위빙은 도착하려는 쪽.
    weaving: bool = False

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
    return DefenseSample(guard.timestamp, tracked, tracked and guard.active, evading, side,
                         evading and dodge.weaving)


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
    wrong_evasion: bool = False
    weaving: bool = False
    untracked: bool = False

    @property
    def outcome(self):
        return "untracked" if self.untracked else "dodged" if self.evaded else "blocked" if self.blocked else "hit"


class DefensePractice:
    cooldown = 2.0
    windup = 1.0
    weave_windup = 1.25
    history_age = .20
    result_wait = .35
    result_seconds = .8

    def __init__(self, attack_order=None):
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
        self.attack_order = tuple(attack_order) if attack_order else None
        self.upcoming = deque(self.attack_order or OPPONENT_ATTACKS[:2])
        self.current_attack = self.upcoming[0]

    def _choose_attack(self):
        if not self.upcoming:
            cycle = list(self.attack_order or OPPONENT_ATTACKS)
            if self.attack_order is None:
                random.shuffle(cycle)
                if cycle[0] == self.current_attack:
                    cycle[0], cycle[1] = cycle[1], cycle[0]
            self.upcoming.extend(cycle)
        self.current_attack = self.upcoming.popleft()

    @property
    def attack_kind(self):
        return self.current_attack.kind

    @property
    def attack_side(self):
        return self.current_attack.side

    @property
    def needs_weave(self):
        return self.current_attack.needs_weave

    @property
    def attack_windup(self):
        return self.weave_windup if self.needs_weave else self.windup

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
        # 추적 누락도 이력에 남긴다. 이미 시작한 상대 공격은 취소하지 않는다.

    def cancel(self, *, force=False):
        """예고한 공격은 경기 종료·명시적 중단 때만 취소할 수 있다."""
        if self.phase == "WINDUP" and not force:
            return False
        self.phase = "WAIT" if self.hp > 0 else "OVER"
        self.next_at = self.impact_at = self.result_until = None
        return True

    def reset_tracking(self):
        """재보정 전 방어 이력만 비운다. 공격·결과 표시의 시계는 유지한다."""
        self.samples.clear()
        if self.phase == "WAIT":
            self.next_at = None

    def finish(self):
        """상대 KO로 경기가 끝나면 예약된 공격과 이후 공격을 중단한다."""
        self.armed = False
        self.cancel(force=True)

    def toggle(self):
        self.enabled = not self.enabled
        self.cancel(force=True)

    def start(self, now):
        if not self.armed and self.hp > 0:
            self.armed = True
            self.started_at = now
            self.next_at = now + self.cooldown

    def update(self, now):
        if not math.isfinite(now):
            raise ValueError("timestamp must be finite")
        latest = self.samples[-1] if self.samples else None
        if not self.enabled:
            self.cancel(force=True)
            return None
        if self.hp <= 0:
            self.phase = "OVER"
            return None
        if not self.armed:
            return None
        if self.phase == "RESULT":
            if now >= self.result_until:
                self.cancel()
            return None
        if self.phase == "WAIT":
            if latest is None or not latest.tracked or now - latest.timestamp > .5:
                self.next_at = None
                return None
            if self.next_at is None:
                self.next_at = now + self.cooldown
            elif now >= self.next_at:
                self._choose_attack()
                self.phase, self.impact_at = "WINDUP", now + self.attack_windup
                self.attack += 1
        elif self.phase == "WINDUP" and now >= self.impact_at:
            # 공격 시점 뒤의 프레임은 처리 완료를 확인하는 용도다.
            # 가드·회피 모두 공격 시점까지 촬영된 마지막 프레임만 사용한다.
            if latest is None or latest.timestamp < self.impact_at:
                if now - self.impact_at <= self.result_wait:
                    return None
                sample = None
            else:
                sample = next((s for s in reversed(self.samples) if s.timestamp <= self.impact_at), None)
            if (sample is None or not sample.tracked or self.impact_at - sample.timestamp > self.history_age
                    or now - latest.timestamp > .5):
                # 방어를 알 수 없어도 뻗기·회수는 끝까지 보여준다. 피해나 회피 성공은 추정하지 않는다.
                self.last_result = DefenseResult(self.attack, self.impact_at, False, 0, self.hp,
                                                 required_side=self.required_evade_side, untracked=True)
                self.phase, self.result_until = "RESULT", now + self.result_seconds
                return self.last_result
            attempting = bool(getattr(sample, "evading", False))
            side = getattr(sample, "evade_side", None)
            weaving = attempting and getattr(sample, "weaving", False)
            wrong_direction = attempting and side != self.required_evade_side
            wrong_evasion = attempting and self.needs_weave and not weaving
            evaded = attempting and not wrong_direction and not wrong_evasion
            # 회피 중 가드는 무효다. 잘못된 방향이면 가드와 겹쳐도 피격된다.
            blocked = sample.active and not attempting
            damage = 0 if evaded or blocked else 10
            self.hp = max(0, self.hp - damage)
            self.blocks += int(blocked)
            self.evades += int(evaded)
            self.hits += int(damage > 0)
            self.last_result = DefenseResult(self.attack, self.impact_at, blocked, damage, self.hp,
                                             evaded, side if attempting else None,
                                             self.required_evade_side, wrong_direction, wrong_evasion, weaving)
            self.phase = "RESULT" if self.hp else "OVER"
            self.result_until = now + self.result_seconds
            return self.last_result
        return None
