import unittest

from punch_detector import PunchEvent
from punch_measurement import PUNCH_SECONDS, PunchMeasurement


class PunchMeasurementTests(unittest.TestCase):
    def setUp(self):
        self.measurement = PunchMeasurement(100)

    def emit(self, timestamp, side="right", kind="straight", phase="extended"):
        self.measurement.observe(PunchEvent(side, phase, timestamp, 1, kind))

    def test_twenty_prompts_in_southpaw_order(self):
        trials = self.measurement.trials
        self.assertEqual([(t.expected, t.number) for t in trials[:10]], [("jab", n) for n in range(1, 11)])
        self.assertEqual([(t.expected, t.number) for t in trials[10:]], [("cross", n) for n in range(1, 11)])
        for trial in trials:
            self.emit(trial.cue_at + .3, side=trial.side)
        for result in self.measurement.summary()["punches"].values():
            self.assertEqual(result, {"attempts": 10, "correct": 10, "wrong": {}, "missed": 0})

    def test_correct_wrong_type_wrong_hand_and_missed_are_distinct(self):
        first, second, third = self.measurement.trials[:3]
        self.emit(first.cue_at + .1)
        self.emit(second.cue_at + .2, kind="hook")
        self.emit(third.cue_at + .2, side="left")
        result = self.measurement.summary()["punches"]["jab"]
        self.assertEqual(result, {"attempts": 10, "correct": 1, "wrong": {"hook": 1, "cross": 1}, "missed": 7})

    def test_first_event_counts_and_extra_events_use_capture_time(self):
        goal = self.measurement.trials[0].cue_at
        self.emit(goal - .01)
        self.emit(goal, kind="uppercut")
        self.emit(goal + .2)
        self.emit(goal + PUNCH_SECONDS)
        self.assertEqual(self.measurement.summary()["extra"], 3)
        self.assertEqual(self.measurement.summary()["punches"]["jab"]["wrong"], {"uppercut": 1})

    def test_only_attack_events_inside_no_punch_phase_are_false_positives(self):
        self.emit(99.9)
        self.emit(self.measurement.punches_end_at)
        self.emit(self.measurement.ends_at - .01)
        self.emit(self.measurement.ends_at - .01, phase="returned")
        self.emit(self.measurement.ends_at)
        result = self.measurement.summary()
        self.assertEqual(result["extra"], 0)
        self.assertEqual(result["no_punch_detections"], 2)
        self.assertEqual(result["no_punch_seconds"], 20)
