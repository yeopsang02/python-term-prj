"""첫 다운의 카운트와 1회 복귀. 실제 초를 세며 라운드 시계와 분리한다."""

import math

from knockout_animation import GET_UP_SECONDS, KO_FALL_SECONDS


FIGHT_BANNER_SECONDS = 1.


class GroggyRecovery:
    def __init__(self):
        self.used = False
        self.phase = None
        self.count_started_at = self.rising_at = self.resumed_at = None
        self.remaining_at_down = None
        self.wait_seconds = self.revive_hp = 0

    @property
    def active(self):
        return self.phase is not None

    def begin(self, remaining, contact_at):
        if self.used or remaining <= 0:
            return False
        self.used = True
        self.remaining_at_down = remaining
        self.wait_seconds, self.revive_hp = (8, 10) if remaining < 30 else (6, 20)
        self.count_started_at = contact_at + KO_FALL_SECONDS
        self.phase = "DOWN"
        return True

    def countdown(self, now):
        return max(0, 10 - math.floor(max(0., now - self.count_started_at))) if self.phase == "COUNT" else None

    def fight_visible(self, now):
        return self.resumed_at is not None and 0 <= now - self.resumed_at < FIGHT_BANNER_SECONDS

    def update(self, now):
        if self.phase == "DOWN" and now >= self.count_started_at:
            self.phase = "COUNT"
        if self.phase == "COUNT" and now >= self.count_started_at + self.wait_seconds:
            self.phase, self.rising_at = "RISING", now
            return "rise"
        if self.phase == "RISING" and now >= self.rising_at + GET_UP_SECONDS:
            self.phase, self.resumed_at = None, now
            return "resume"
        return None
