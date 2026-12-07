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
        self.game.observe(DefenseSample(now, True, guard, evade,
                                       self.game.required_evade_side if evade else None))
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
        self.side = DodgeStatus("LEFT", .32, 1, {"left": 0, "right": 0}, True, 0, True)

    def test_confirmed_side_position_protects_without_vertical_motion(self):
        sample = defense_sample(self.guard, self.side)
        self.assertTrue(sample.evading)
        self.assertIsNone(self.side.last_event)
        self.assertEqual(sample.timestamp, self.guard.timestamp)

    def test_completed_duck_or_weave_is_not_current_evasion(self):
        recovered = replace(self.side, state="CENTER", offset=0, active=False,
                            last_event=DodgeEvent("left", 9.9, 1))
        self.assertFalse(defense_sample(self.guard, recovered).evading)

    def test_state_without_confirmed_side_is_not_evasion(self):
        self.assertFalse(defense_sample(self.guard, replace(self.side, state="CENTER")).evading)

    def test_missing_or_uncalibrated_head_is_not_evasion(self):
        for status in (replace(self.side, tracked=False), replace(self.side, calibration=0)):
            sample = defense_sample(self.guard, status)
            self.assertFalse(sample.tracked)
            self.assertFalse(sample.evading)

    def test_real_position_detector_distinguishes_lowering_from_upright_side_motion(self):
        for lower, guard, expected in ((True, False, "dodged"), (False, False, "hit"), (False, True, "blocked")):
            with self.subTest(lower=lower, guard=guard):
                detector, game, entries, results = DodgeDetector(), DefensePractice(), [], []
                impact = 1 + game.cooldown + game.windup
                for index in range(111):
                    now = index * .05
                    at_side = impact - .45 <= now <= impact + .2
                    entries.extend(detector.update(now, HeadObservation(252 if at_side else 320, 200,
                                                                       y=244 if at_side and lower else 200,
                                                                       frame_height=480)))
                    game.observe(defense_sample(GuardStatus(now, True, guard, guard), detector.snapshot()))
                    if index == 20:
                        game.start(now)
                    current = game.update(now)
                    if current:
                        results.append(current.outcome)
                self.assertEqual([e.side for e in entries], ["right"] if lower else [])
                self.assertEqual(results, [expected])

    def test_holding_one_edge_only_avoids_matching_screen_side_attacks(self):
        detector, game, results, entries = DodgeDetector(), DefensePractice(), [], []
        for index in range(221):
            now = index * .05
            entries.extend(detector.update(now, HeadObservation(388 if now >= 1 else 320, 200,
                                                               y=244 if now >= 1 else 200)))
            game.observe(defense_sample(GuardStatus(now, True), detector.snapshot()))
            if index == 20:
                game.start(now)
            if index >= 20:
                result = game.update(now)
                if result:
                    results.append(result.outcome)
        self.assertEqual(results, ["hit", "dodged"])
        self.assertEqual(len(entries), 1)
        self.assertEqual((game.hp, game.evades), (90, 1))


if __name__ == "__main__":
    unittest.main()
