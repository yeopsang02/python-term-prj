"""가드 자세와 공격 도착 시점의 방어/피해 계약을 확인한다."""

from types import SimpleNamespace as Item
import unittest

from defense_practice import DefensePractice
from guard_detector import GuardStatus, guard_status
from punch_detector import ArmObservation


def point(x=.5, y=.4, visibility=.99):
    return Item(x=x, y=y, z=0, visibility=visibility, presence=.99)


class GuardFeatureTests(unittest.TestCase):
    def setUp(self):
        self.pose = [point() for _ in range(33)]
        self.pose[0] = point(.5, .3)
        self.pose[11], self.pose[12] = point(.7, .55), point(.3, .55)
        self.pose[15], self.pose[16] = point(.65, .32), point(.35, .32)

    def status(self, **kwargs):
        return guard_status(1, self.pose, kwargs.get("hands", {}), kwargs.get("observations", {}), 640, 480)

    def test_both_wrists_near_face_guard_immediately(self):
        self.assertTrue(self.status().active)

    def test_one_lowered_hand_opens_guard(self):
        self.pose[15].y = .7
        status = self.status()
        self.assertTrue(status.tracked)
        self.assertFalse(status.active)

    def test_missing_wrist_is_open_guard_while_body_is_tracked(self):
        self.pose[15].visibility = .1
        status = self.status()
        self.assertTrue(status.tracked)
        self.assertFalse(status.active)

    def test_hidden_nose_uses_visible_ears(self):
        self.pose[0].visibility = .1
        self.assertTrue(self.status().tracked)

    def test_hidden_face_and_ears_are_unknown_tracking(self):
        for index in (0, 7, 8):
            self.pose[index].visibility = .1
        self.assertFalse(self.status().tracked)

    def test_extended_arm_cannot_guard_even_if_projected_near_face(self):
        extended = ArmObservation(165, .98, .7, .2, .9)
        self.assertFalse(self.status(observations={"left": extended}).active)

    def test_large_approaching_hand_cannot_guard(self):
        hand = Item(landmarks=[point(.65, .32)], scale=.6, extent=1.1)
        self.assertFalse(self.status(hands={"left": hand}).active)

    def test_no_fist_classification_is_required_for_visible_guard_posture(self):
        folded = ArmObservation(85, .6, .3, 0, 0)
        self.assertTrue(self.status(observations={"left": folded, "right": folded}).active)

    def test_empty_body_is_not_guard(self):
        self.pose = []
        self.assertFalse(self.status().active)


class DefenseTimingTests(unittest.TestCase):
    def setUp(self):
        self.game = DefensePractice()

    def at(self, timestamp, active, tracked=True):
        self.game.observe(GuardStatus(timestamp, tracked, active, active))
        return self.game.update(timestamp)

    def windup(self):
        self.game.start(0)
        self.at(0, True)
        self.at(3, True)
        self.assertEqual((self.game.phase, self.game.impact_at), ("WINDUP", 4))

    def test_guard_alone_does_not_start_before_explicit_start(self):
        self.at(0, False)
        self.at(10, False)
        self.assertFalse(self.game.armed)
        self.assertEqual(self.game.hp, 100)
        self.at(11, True)
        self.assertFalse(self.game.armed)
        self.game.start(11)
        self.assertTrue(self.game.armed)

    def test_guard_at_impact_blocks_all_damage(self):
        self.windup()
        result = self.at(4, True)
        self.assertEqual((result.blocked, result.damage, result.hp), (True, 0, 100))

    def test_open_guard_at_impact_causes_ten_damage(self):
        self.windup()
        result = self.at(4, False)
        self.assertEqual((result.blocked, result.damage, result.hp), (False, 10, 90))

    def test_guarding_early_but_releasing_before_impact_does_not_block(self):
        self.windup()
        self.at(3.9, True)
        result = self.at(4, False)
        self.assertFalse(result.blocked)

    def test_guard_raised_after_impact_does_not_retroactively_block(self):
        self.windup()
        self.at(3.95, False)
        result = self.at(4.05, True)
        self.assertFalse(result.blocked)
        self.assertEqual(result.hp, 90)

    def test_guard_released_after_impact_does_not_retroactively_take_damage(self):
        self.windup()
        self.at(3.95, True)
        result = self.at(4.05, False)
        self.assertTrue(result.blocked)

    def test_waits_for_inference_watermark_then_uses_preimpact_sample(self):
        self.windup()
        self.at(3.95, True)
        self.assertIsNone(self.game.update(4.02))
        self.assertEqual(self.game.phase, "WINDUP")
        self.assertTrue(self.at(4.08, False).blocked)

    def test_one_attack_damages_only_once(self):
        self.windup()
        self.at(4, False)
        for index in range(1, 10):
            self.at(4 + index * .02, False)
        self.assertEqual((self.game.hp, self.game.hits), (90, 1))

    def test_unknown_tracking_keeps_pending_attack_and_finishes_without_damage(self):
        self.windup()
        self.at(3.9, False, tracked=False)
        self.assertEqual((self.game.phase, self.game.impact_at), ("WINDUP", 4))
        result = self.at(4.1, False)
        self.assertEqual((result.outcome, self.game.phase), ("untracked", "RESULT"))
        self.assertEqual((self.game.hp, self.game.hits), (100, 0))

    def test_stale_video_cannot_resolve_damage(self):
        self.windup()
        self.game.update(4.2)
        self.assertEqual(self.game.phase, "WINDUP")
        result = self.game.update(4.4)
        self.assertTrue(result.untracked)
        self.assertEqual(self.game.hp, 100)

    def test_impact_with_no_recent_preimpact_sample_completes_without_scoring(self):
        self.windup()
        self.assertEqual(self.at(4.05, True).outcome, "untracked")
        self.assertEqual((self.game.phase, self.game.hp), ("RESULT", 100))

    def test_inference_timeout_does_not_assume_a_guard_or_hit(self):
        self.windup()
        self.at(3.95, False)
        self.assertTrue(self.game.update(4.4).untracked)
        self.assertEqual((self.game.phase, self.game.hits), ("RESULT", 0))

    def test_disabled_guard_training_has_no_incoming_damage(self):
        self.windup()
        self.game.toggle()
        self.at(4, False)
        self.assertEqual((self.game.phase, self.game.hp), ("WAIT", 100))

    def test_zero_hp_stops_attacks(self):
        self.windup()
        self.game.hp = 10
        self.at(4, False)
        self.at(4.1, True)
        self.assertEqual((self.game.hp, self.game.phase), (0, "OVER"))


if __name__ == "__main__":
    unittest.main()
