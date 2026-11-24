"""같은 공격에 대한 현재 회피·가드·피격과 과거 완료 이벤트의 분리를 검증한다."""

from dataclasses import replace
import unittest

from defense_practice import DefensePractice, DefenseSample, defense_sample
from guard_detector import GuardStatus
from dodge_detector import DodgeDetector, DodgeStatus, DodgeEvent, HeadObservation


class CombinedDefenseTests(unittest.TestCase):
    def setUp(self):
        self.game = DefensePractice()
        self.game.start(0)
        self.at(0, guard=False, evade=False)
        self.at(3, guard=False, evade=False)
        self.assertEqual(self.game.impact_at, 4)

    def at(self, now, guard=False, evade=False):
        self.game.observe(DefenseSample(now, True, guard, evade))
        return self.game.update(now)

    def test_evasion_at_impact_prevents_all_damage(self):
        result = self.at(4, evade=True)
        self.assertEqual((result.outcome, result.hp), ("dodged", 100))
        self.assertEqual((self.game.evades, self.game.blocks, self.game.hits), (1, 0, 0))

    def test_guard_is_used_when_not_evading(self):
        self.assertEqual(self.at(4, guard=True).outcome, "blocked")

    def test_neither_evasion_nor_guard_causes_damage(self):
        result = self.at(4)
        self.assertEqual((result.outcome, result.damage, result.hp), ("hit", 10, 90))

    def test_evasion_and_guard_together_count_only_as_one_evasion(self):
        self.at(4, guard=True, evade=True)
        self.assertEqual((self.game.evades, self.game.blocks, self.game.hits), (1, 0, 0))

    def test_early_evasion_that_ends_before_impact_does_not_protect(self):
        self.at(3.8, evade=True)
        self.assertEqual(self.at(4).outcome, "hit")

    def test_late_evasion_does_not_change_preimpact_hit(self):
        self.at(3.95)
        self.assertEqual(self.at(4.05, evade=True).outcome, "hit")

    def test_rising_after_impact_does_not_retroactively_take_damage(self):
        self.at(3.95, evade=True)
        self.assertEqual(self.at(4.05).outcome, "dodged")

    def test_one_attack_does_not_repeat_evasion_or_guard_counts(self):
        self.at(4, guard=True, evade=True)
        for index in range(1, 10):
            self.at(4 + index * .02, guard=True, evade=True)
        self.assertEqual((self.game.evades, self.game.blocks, self.game.hits), (1, 0, 0))


class SameFrameStateTests(unittest.TestCase):
    def setUp(self):
        self.guard = GuardStatus(10, True, False, False)
        self.low = DodgeStatus("LOW", .22, 1, {"left": 0, "right": 0}, True, .25, True)

    def test_low_posture_protects_before_any_completed_motion_event(self):
        sample = defense_sample(self.guard, self.low)
        self.assertTrue(sample.evading)
        self.assertIsNone(self.low.last_event)
        self.assertEqual(sample.timestamp, self.guard.timestamp)

    def test_completed_duck_or_weave_is_not_current_evasion(self):
        recovered = replace(self.low, state="RECOVER", vertical=0, active=False,
                            last_event=DodgeEvent("left", 9.9, 1, "weave", "right"))
        self.assertFalse(defense_sample(self.guard, recovered).evading)

    def test_timed_out_low_pose_does_not_keep_protecting(self):
        self.assertFalse(defense_sample(self.guard, replace(self.low, state="WAIT_CENTER")).evading)

    def test_missing_or_uncalibrated_head_is_not_evasion(self):
        for status in (replace(self.low, tracked=False), replace(self.low, calibration=0)):
            sample = defense_sample(self.guard, status)
            self.assertFalse(sample.tracked)
            self.assertFalse(sample.evading)

    def test_real_motion_detector_evades_before_duck_completion(self):
        detector, game, completed, result = DodgeDetector(), DefensePractice(), [], None
        for index in range(111):
            now = index * .05
            low = 4.55 <= now <= 5.2
            completed.extend(detector.update(now, HeadObservation(364 if low else 320, 200, y=248 if low else 200)))
            game.observe(defense_sample(GuardStatus(now, True), detector.snapshot()))
            if index == 20:
                game.start(now)
            if index >= 20:
                current = game.update(now)
                if current:
                    result = current
                    self.assertEqual(completed, [])
        self.assertIsNotNone(result)
        self.assertEqual(result.outcome, "dodged")


if __name__ == "__main__":
    unittest.main()
