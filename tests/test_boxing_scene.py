"""판정 시각과 1인칭 모션의 연결, 양손 연타의 독립성을 확인한다."""

from types import SimpleNamespace as Item
import unittest

from boxing_scene import BoxingAnimation, opponent_pose
from defense_practice import DefensePractice, DefenseSample


class BoxingSceneTests(unittest.TestCase):
    def setUp(self):
        self.defense = DefensePractice()
        self.defense.start(0)

    def at(self, now):
        self.defense.observe(DefenseSample(now, True, True))
        return self.defense.update(now)

    def test_opponent_alternates_jab_and_cross_between_real_attacks(self):
        self.at(2)
        self.assertEqual((self.defense.attack_kind, self.defense.attack_side), ("jab", "left"))
        self.at(3)
        self.at(3.81)
        self.at(3.82)
        self.at(5.83)
        self.assertEqual((self.defense.attack_kind, self.defense.attack_side), ("cross", "right"))

    def test_incoming_glove_reaches_full_extension_at_actual_impact(self):
        self.at(2)
        early = opponent_pose(self.defense, 2.5)
        late = opponent_pose(self.defense, 2.9)
        impact = opponent_pose(self.defense, self.defense.impact_at)
        self.assertEqual(early.extension, 0)
        self.assertTrue(0 < late.extension < impact.extension)
        self.assertAlmostEqual(impact.extension, 1)

    def test_resolved_attack_retracts_without_starting_another_hit(self):
        self.at(2)
        self.at(3)
        self.assertAlmostEqual(opponent_pose(self.defense, 3).extension, 1)
        self.assertEqual(opponent_pose(self.defense, 3.3).extension, 0)
        self.assertEqual(self.defense.blocks, 1)

    def test_tracking_cancellation_removes_pending_incoming_punch(self):
        self.at(2)
        self.defense.observe(DefenseSample(2.9, False, False))
        self.assertEqual(opponent_pose(self.defense, 3).extension, 0)
        self.assertEqual(self.defense.hp, 100)

    def test_fast_jab_cross_preserve_both_glove_animations(self):
        animation = BoxingAnimation()
        ready = Item(state="READY", progress=0)
        animation.hit("right", 10)
        animation.hit("left", 10.04)
        self.assertGreater(animation.extension("right", ready, 10.05), .9)
        self.assertGreater(animation.extension("left", ready, 10.05), .9)
        self.assertEqual(animation.extension("right", ready, 10.4), 0)
        self.assertEqual(animation.extension("left", ready, 10.4), 0)

    def test_held_extension_stays_out_until_observed_return(self):
        animation = BoxingAnimation()
        animation.hit("right", 10)
        self.assertEqual(animation.extension("right", Item(state="EXTENDED", progress=.8), 11), 1)
        self.assertAlmostEqual(animation.extension("right", Item(state="RETURNING", progress=.3), 11), .5)
        self.assertEqual(animation.extension("right", Item(state="READY", progress=0), 11), 0)

    def test_calibration_pose_does_not_throw_a_visual_punch(self):
        animation = BoxingAnimation()
        self.assertEqual(animation.extension("left", Item(state="CAPTURING_EXTENSION", progress=1), 11), 0)


if __name__ == "__main__":
    unittest.main()
