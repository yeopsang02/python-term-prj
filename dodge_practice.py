"""더킹·위빙의 종류와 방향을 안내하는 연습 규칙."""


class DodgePractice:
    response_seconds = 3.0
    sequence = (("duck", "left"), ("duck", "right"), ("weave", "right"), ("weave", "left"))

    def __init__(self):
        self.phase = "WAIT"
        self.index = 0
        self.kind, self.side = self.sequence[0]
        self.opened = self.deadline = None
        self.successes = self.misses = 0
        self.last_message = ""

    def accept(self, event):
        if self.phase != "CUE" or not self.opened <= event.timestamp <= self.deadline:
            return False
        success = event.side == self.side and event.kind == self.kind
        self.successes += success
        self.misses += not success
        self.phase = "RESULT"
        self.deadline = event.timestamp + .9
        self.last_message = ("DUCK!" if self.kind == "duck" else "WEAVE!") if success else "종류와 방향을 확인하세요"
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
                self.phase, self.opened, self.deadline = "CUE", now, now + self.response_seconds
        elif self.phase == "CUE" and now > self.deadline:
            self.misses += 1
            self.phase, self.last_message, self.deadline = "RESULT", "다음 공격을 준비하세요", now + .9
        elif self.phase == "RESULT" and now >= self.deadline:
            self.phase, self.opened, self.deadline = "WAIT", None, None
            self.index = (self.index + 1) % len(self.sequence)
            self.kind, self.side = self.sequence[self.index]
