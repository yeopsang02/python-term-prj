"""한 라운드의 시계와 최종 결과. 화면과 입력 장치에 의존하지 않는다."""

from dataclasses import dataclass


ROUND_SECONDS = 90


@dataclass(frozen=True)
class MatchResult:
    outcome: str
    reason: str
    player_hp: int
    opponent_hp: int
    elapsed: float


class MatchRound:
    def __init__(self):
        self.started_at = None
        self.result = None
        self.paused_at = None
        self.paused_seconds = 0.

    @property
    def started(self):
        return self.started_at is not None

    @property
    def running(self):
        return self.started and self.result is None and not self.paused

    @property
    def paused(self):
        return self.paused_at is not None

    @property
    def deadline(self):
        return self.started_at + ROUND_SECONDS + self.paused_seconds if self.started else None

    def start(self, now):
        if not self.started:
            self.started_at = now

    def pause(self, now):
        if self.running:
            self.paused_at = now

    def resume(self, now):
        if self.paused:
            self.paused_seconds += max(0., now - self.paused_at)
            self.paused_at = None

    def remaining(self, now):
        if self.result is not None:
            return ROUND_SECONDS - self.result.elapsed
        clock_now = self.paused_at if self.paused else now
        return max(0, min(ROUND_SECONDS, self.deadline - clock_now)) if self.started else ROUND_SECONDS

    def allows_defense_update(self, now, impact_at):
        return self.running and (now < self.deadline or impact_at is not None and impact_at < self.deadline)

    def update(self, now, player_hp, opponent_hp):
        if not self.running:
            return None
        if player_hp <= 0 or opponent_hp <= 0:
            reason = "ko"
        elif now >= self.deadline:
            reason = "time"
        else:
            return None
        outcome = "won" if player_hp > opponent_hp else "lost" if player_hp < opponent_hp else "draw"
        self.result = MatchResult(outcome, reason, player_hp, opponent_hp, ROUND_SECONDS - self.remaining(now))
        return self.result
