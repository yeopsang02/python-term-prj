"""판정 시각과 1인칭 모션의 연결, 양손 연타의 독립성을 확인한다."""

from types import SimpleNamespace as Item
import unittest

from boxing_scene import AttackPose, BoxingAnimation, opponent_body_pose, opponent_glove_path, opponent_pose
from defense_practice import DefensePractice, DefenseSample, OPPONENT_ATTACKS, OpponentAttack


class BoxingSceneTests(unittest.TestCase):
    def setUp(self):
        self.defense = DefensePractice()
        self.defense.start(0)

    def at(self, now):
        self.defense.observe(DefenseSample(now, True, True))
        return self.defense.update(now)

    def test_opponent_opens_with_jab_and_cross(self):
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

    def test_hooks_and_uppercuts_have_distinct_preparation_and_arrival(self):
        for kind in ("hook", "uppercut"):
            self.defense = DefensePractice((OpponentAttack(kind, "right"),))
            self.defense.start(0)
            self.at(2)
            late = opponent_pose(self.defense, 2.6)
            impact = opponent_pose(self.defense, self.defense.impact_at)
            self.assertEqual((late.kind, late.side, late.extension), (kind, "right", 0))
            self.assertAlmostEqual(impact.extension, 1)
        for sign in (-1, 1):
            hook_start, _ = opponent_glove_path("hook", sign, 0, 1, 349, 0)
            upper_start, _ = opponent_glove_path("uppercut", sign, 0, 1, 349, 0)
            hook_end, _ = opponent_glove_path("hook", sign, 1, 1, 349, 0)
            upper_end, _ = opponent_glove_path("uppercut", sign, 1, 1, 349, 0)
            self.assertGreater((hook_start[0] - 349) * sign, 120)
            self.assertLess((hook_end[0] - 349) * sign, 0)
            self.assertGreater(upper_start[1] - upper_end[1], 70)

    def test_preparation_changes_the_chest_hips_and_shoulders_for_either_hand(self):
        for side, sign in (("left", 1), ("right", -1)):
            jab = opponent_body_pose(AttackPose(side, "jab", preparation=1), 0)
            hook = opponent_body_pose(AttackPose(side, "hook", preparation=1), 0)
            upper = opponent_body_pose(AttackPose(side, "uppercut", preparation=1), 0)
            self.assertGreater(sign * (hook.chest_x - jab.chest_x), 15)
            self.assertGreater(sign * (hook.shoulder_tilt - jab.shoulder_tilt), 10)
            self.assertGreater(upper.chest_y - jab.chest_y, 20)
            self.assertGreater(upper.hip_y - jab.hip_y, 7)
            contact = opponent_body_pose(AttackPose(side, "uppercut", 1, 1), 0)
            self.assertLess(contact.chest_y, -10)
            self.assertLess(sign * contact.chest_x, 0)

    def test_every_attack_reaches_contact_on_time_and_returns_to_idle(self):
        for attack in OPPONENT_ATTACKS:
            with self.subTest(attack=attack):
                self.defense = DefensePractice((attack,))
                self.defense.start(0)
                self.at(2)
                impact = self.defense.impact_at
                self.assertEqual(opponent_pose(self.defense, impact).extension, 1)
                self.at(impact)
                early_return = opponent_pose(self.defense, impact + .08)
                settled = opponent_pose(self.defense, impact + .4)
                idle = opponent_body_pose(AttackPose(attack.side, attack.kind), impact + .4)
                self.assertTrue(0 < early_return.extension < 1)
                self.assertEqual(opponent_body_pose(settled, impact + .4), idle)

    def test_resolved_attack_retracts_without_starting_another_hit(self):
        self.at(2)
        self.at(3)
        self.assertAlmostEqual(opponent_pose(self.defense, 3).extension, 1)
        self.assertEqual(opponent_pose(self.defense, 3.3).extension, 0)
        self.assertEqual(self.defense.blocks, 1)

    def test_tracking_loss_does_not_remove_pending_incoming_punch(self):
        self.at(2)
        self.defense.observe(DefenseSample(2.9, False, False))
        self.defense.update(2.9)
        self.assertEqual(opponent_pose(self.defense, 3).extension, 1)
        self.assertEqual(self.defense.hp, 100)

    def test_fast_jab_cross_keep_both_hands_visible_through_recovery(self):
        animation = BoxingAnimation()
        ready = Item(state="READY", progress=0)
        animation.hit("right", 10)
        animation.hit("left", 10.04)
        self.assertGreater(animation.extension("right", ready, 10.1), .8)
        self.assertGreater(animation.extension("left", ready, 10.1), 0)
        self.assertGreater(animation.extension("right", ready, 10.2), 0)
        self.assertGreater(animation.extension("left", ready, 10.2), .8)
        self.assertEqual(animation.extension("right", ready, 10.6), 0)
        self.assertEqual(animation.extension("left", ready, 10.6), 0)

    def test_player_impact_shakes_toward_one_side_and_fades(self):
        animation = BoxingAnimation()
        self.assertEqual(animation.player_impact(10).flash, 0)
        animation.receive_hit(10, "left")
        self.assertLess(animation.player_impact(10).x, 0)
        self.assertGreater(animation.player_impact(10).flash, animation.player_impact(10.1).flash)
        self.assertEqual(animation.player_impact(10.25).flash, 0)
        animation.receive_hit(11, "right")
        self.assertGreater(animation.player_impact(11).x, 0)

    def test_held_extension_completes_one_clip_then_stays_in_guard(self):
        animation = BoxingAnimation()
        animation.hit("right", 10)
        self.assertGreater(animation.extension("right", Item(state="EXTENDED", progress=.8), 10.12), .99)
        self.assertEqual(animation.extension("right", Item(state="EXTENDED", progress=.8), 11), 0)
        self.assertEqual(animation.extension("right", Item(state="RETURNING", progress=.3), 11), 0)
        self.assertEqual(animation.extension("right", Item(state="READY", progress=0), 11), 0)

    def test_hit_flash_recoil_and_sound_event_arrive_at_visual_contact(self):
        animation = BoxingAnimation()
        animation.hit("right", 10)
        contact = 10 + animation.punches["right"].timing.load + animation.punches["right"].timing.strike
        self.assertEqual(animation.update(1 / 60, contact - .001), [])
        self.assertLess(animation.last_hit, 0)
        self.assertEqual(animation.particles, [])
        self.assertEqual(animation.update(1 / 60, contact), ["right"])
        self.assertEqual(animation.last_hit, contact)
        self.assertTrue(animation.particles)
        self.assertEqual(animation.update(1 / 60, contact + .01), [])

    def test_a_long_frame_delivers_contacts_in_visual_time_order(self):
        animation = BoxingAnimation()
        animation.hit("left", 10, "hook")
        animation.hit("right", 10.04, "straight")
        self.assertEqual(animation.update(.3, 10.3), ["right", "left"])
        self.assertEqual((animation.side, animation.kind), ("left", "hook"))

    def test_calibration_pose_does_not_throw_a_visual_punch(self):
        animation = BoxingAnimation()
        self.assertEqual(animation.extension("left", Item(state="CAPTURING_EXTENSION", progress=1), 11), 0)


if __name__ == "__main__":
    unittest.main()
