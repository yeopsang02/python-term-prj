"""점검창의 안내 시각과 촬영 시각을 대조해 펀치를 집계한다."""

from dataclasses import dataclass

from punch_detector import punch_name


REPETITIONS = 10
TRIAL_SECONDS = 3
PREPARE_SECONDS = 1
PUNCH_SECONDS = 1.5
NO_PUNCH_SECONDS = 20


@dataclass
class PunchTrial:
    side: str
    number: int
    cue_at: float
    detected: str | None = None

    @property
    def expected(self):
        return punch_name(self.side)


class PunchMeasurement:
    def __init__(self, started_at):
        self.started_at = started_at
        self.trials = [
            PunchTrial(side, number + 1,
                       started_at + (block * REPETITIONS + number) * TRIAL_SECONDS + PREPARE_SECONDS)
            for block, side in enumerate(("right", "left"))
            for number in range(REPETITIONS)
        ]
        self.punches_end_at = started_at + len(self.trials) * TRIAL_SECONDS
        self.ends_at = self.punches_end_at + NO_PUNCH_SECONDS
        self.extra = 0
        self.no_punch_detections = 0

    def trial_at(self, timestamp):
        if self.started_at <= timestamp < self.punches_end_at:
            return self.trials[int((timestamp - self.started_at) / TRIAL_SECONDS)]
        return None

    def observe(self, event):
        if event.phase != "extended" or not self.started_at <= event.timestamp < self.ends_at:
            return
        trial = self.trial_at(event.timestamp)
        if trial is None:
            self.no_punch_detections += 1
        elif not trial.cue_at <= event.timestamp < trial.cue_at + PUNCH_SECONDS or trial.detected is not None:
            self.extra += 1
        else:
            trial.detected = punch_name(event.side, event.kind)

    def summary(self):
        by_punch = {}
        for trial in self.trials:
            result = by_punch.setdefault(trial.expected, {"attempts": 0, "correct": 0, "wrong": {}, "missed": 0})
            result["attempts"] += 1
            if trial.detected == trial.expected:
                result["correct"] += 1
            elif trial.detected is None:
                result["missed"] += 1
            else:
                wrong = result["wrong"]
                wrong[trial.detected] = wrong.get(trial.detected, 0) + 1
        return {"punches": by_punch, "extra": self.extra, "no_punch_seconds": NO_PUNCH_SECONDS,
                "no_punch_detections": self.no_punch_detections}
