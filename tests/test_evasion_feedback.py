"""더킹·위빙 회피 성공의 시각 감속과 실제 방어 판정의 독립성을 확인한다."""

import unittest

from boxing_scene import BoxingAnimation, EVASION_SLOW_SECONDS, opponent_glove_path, opponent_pose
from defense_practice import DefensePractice, DefenseSample, OpponentAttack
from match_round import MatchRound, ROUND_SECONDS


class EvasionFeedbackTests(unittest.TestCase):
    def resolve(self, *, side="left", evading=True, weaving=True, correct=True, kind="hook"):
        defense = DefensePractice((OpponentAttack(kind, side),))
        defense.start(0)
        defense.observe(DefenseSample(2, True, False))
        defense.update(2)
        target = defense.required_evade_side
        if not correct:
            target = "left" if target == "right" else "right"
        at = defense.impact_at
        defense.observe(DefenseSample(at, True, not evading, evading, target, weaving))
        return defense, defense.update(at)

    def test_successful_weave_keeps_glove_extended_through_a_slow_sideways_pass(self):
        for side in ("left", "right"):
            defense, result = self.resolve(side=side)
            at = result.impact_at
            self.assertTrue(result.evaded)
            self.assertEqual(opponent_pose(defense, at).extension, 1)
            early = opponent_pose(defense, at + .1)
            slow = opponent_pose(defense, at + .4)
            self.assertEqual((early.extension, slow.extension), (1, 1))
            self.assertGreater(abs(early.miss_offset), 0)
            self.assertGreater(abs(slow.miss_offset), abs(early.miss_offset))
            self.assertLess(slow.miss_offset if result.evade_side == "right" else -slow.miss_offset, 0)
            self.assertEqual(opponent_pose(defense, at + .79).extension, 0)
            self.assertEqual((defense.hp, defense.evades), (100, 1))

    def test_block_wrong_direction_and_wrong_motion_keep_normal_speed(self):
        for options in ({"evading": False}, {"correct": False}, {"weaving": False}):
            with self.subTest(options=options):
                defense, result = self.resolve(**options)
                self.assertFalse(result.evaded)
                pose = opponent_pose(defense, result.impact_at + .4)
                self.assertEqual((pose.extension, pose.miss_offset), (0, 0))

    def test_successful_duck_also_slows_the_missed_opponent_glove(self):
        for kind in ("jab", "cross"):
            defense, result = self.resolve(kind=kind, weaving=False)
            self.assertTrue(result.evaded)
            self.assertFalse(result.weaving)
            at = result.impact_at
            self.assertEqual(opponent_pose(defense, at).extension, 1)
            self.assertEqual(opponent_pose(defense, at + .2).extension, 1)
            self.assertGreater(abs(opponent_pose(defense, at + .2).miss_offset), 20)
            self.assertEqual(opponent_pose(defense, at + .79).extension, 0)
            self.assertEqual((defense.hp, defense.evades), (100, 1))
            match = MatchRound()
            match.start(at)
            self.assertAlmostEqual(match.remaining(at + .55), ROUND_SECONDS - .55)

    def test_wrong_way_duck_does_not_trigger_slow_motion(self):
        defense, result = self.resolve(kind="jab", weaving=False, correct=False)
        self.assertFalse(result.evaded)
        self.assertEqual(opponent_pose(defense, result.impact_at + .4).extension, 0)
        self.assertEqual(defense.hp, 90)

    def test_pass_continues_into_recovery_and_does_not_delay_next_attack_or_clock(self):
        defense, result = self.resolve()
        at = result.impact_at
        before = opponent_pose(defense, at + EVASION_SLOW_SECONDS - .00001)
        after = opponent_pose(defense, at + EVASION_SLOW_SECONDS + .00001)
        self.assertLess(abs(before.extension - after.extension), .001)
        self.assertLess(abs(before.miss_offset - after.miss_offset), .001)
        for age in (.1, .3, .55, .79, .81):
            defense.observe(DefenseSample(at + age, True, False))
            self.assertIsNone(defense.update(at + age))
        self.assertEqual((defense.phase, defense.evades, defense.hp), ("WAIT", 1, 100))
        self.assertIsNone(defense.impact_at)
        self.assertEqual(opponent_pose(defense, at + .82).extension, 0)
        match = MatchRound()
        match.start(at)
        self.assertAlmostEqual(match.remaining(at + .55), ROUND_SECONDS - .55)

    def test_tracking_loss_after_success_does_not_clear_slow_punch(self):
        defense, result = self.resolve()
        defense.observe(DefenseSample(result.impact_at + .1, False, False))
        defense.update(result.impact_at + .1)
        pose = opponent_pose(defense, result.impact_at + .1)
        self.assertEqual(pose.extension, 1)
        self.assertNotEqual(pose.miss_offset, 0)

    def test_missed_glove_path_moves_sideways_and_joins_arm_endpoint(self):
        normal, _ = opponent_glove_path("hook", 1, .9, 0, 349, 0)
        missed, _ = opponent_glove_path("hook", 1, .9, 0, 349, 0, miss_offset=-80)
        self.assertAlmostEqual(missed[0] - normal[0], -72)
        self.assertLess(missed[1], normal[1])

    def test_success_feedback_lasts_a_second_then_fades_and_hit_clears_it(self):
        animation = BoxingAnimation()
        self.assertEqual(animation.evasion_strength(10), 0)
        animation.receive_evasion(10, "right", True)
        self.assertEqual(animation.evasion_strength(9.9), 0)
        self.assertEqual(animation.evasion_strength(10.5), 1)
        self.assertTrue(0 < animation.evasion_strength(11) < 1)
        self.assertEqual(animation.evasion_strength(11.06), 0)
        animation.receive_hit(10.6, "left")
        self.assertEqual(animation.evasion_strength(10.6), 0)


if __name__ == "__main__":
    unittest.main()
