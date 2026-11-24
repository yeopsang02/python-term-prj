"""좌우 공격 예고에 맞춰 회피하는 작은 연습 규칙. 실제 적 AI와는 독립."""


class DodgePractice:
    def __init__(self):
        self.phase = "WAIT"
        self.side = "left"
        self.opened = self.deadline = None
        self.successes = self.misses = 0
        self.last_message = ""

    def accept(self, event):
        if self.phase != "CUE" or not self.opened <= event.timestamp <= self.deadline:
            return False
        success = event.side == self.side
        self.successes += success
        self.misses += not success
        self.phase = "RESULT"
        self.deadline = event.timestamp + .9
        self.last_message = "DODGE!" if success else "반대 방향이에요"
        return success

    def update(self, now, available, ready):
        if not available:
            self.phase, self.opened, self.deadline = "WAIT", None, None
            return
        if self.phase == "WAIT":
            if not ready:
                self.deadline = None
            elif self.deadline is None:
                self.deadline = now + 3.0
            elif now >= self.deadline:
                self.phase, self.opened, self.deadline = "CUE", now, now + 2.0
        elif self.phase == "CUE" and now > self.deadline:
            self.misses += 1
            self.phase, self.last_message, self.deadline = "RESULT", "다음 공격을 준비하세요", now + .9
        elif self.phase == "RESULT" and now >= self.deadline:
            self.phase, self.opened, self.deadline = "WAIT", None, None
            self.side = "right" if self.side == "left" else "left"
