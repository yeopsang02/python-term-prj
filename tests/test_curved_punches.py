"""양손 곡선 펀치의 종류·타격·회수와 직선 펀치 중복 방지를 검사한다."""

from dataclasses import replace
import unittest

from punch_detector import ArmObservation, ArmPunchDetector, PunchConfig, PunchEvent
from punch_delivery import PunchDelivery, dispatch_punch
from sandbag_session import KeyboardInput, SandbagSession
from boxing_scene import BoxingAnimation, player_glove_pose


CONFIG = replace(PunchConfig(), calibration_seconds=.15, calibration_samples=3,
                 reference_seconds=.15, reference_samples=3, rearm_seconds=.05)


class CurvedPunchTests(unittest.TestCase):
    def teach(self, side="left", step=.05):
        self.side, self.step, self.now, self.events = side, step, 0, []
        self.sign = 1 if side == "left" else -1
        self.guard = ArmObservation(95, .7, .3, .2, .95, hand_extent=.3,
                                    wrist_x=self.sign * .45, wrist_y=-.45)
        self.full = replace(self.guard, angle=165, reach=.98, forward=.8, hand_scale=.45, hand_extent=.7)
        self.arm = ArmPunchDetector(side, CONFIG)
        self.feed(self.guard, 25)
        self.arm.request_extension_reference()
        self.feed(self.full, 20)
        self.feed(self.guard, 12)
        self.assertEqual(self.arm.state, "READY")

    def setUp(self):
        self.teach()

    def feed(self, observation, frames=1, *, suppress_attack=False):
        for _ in range(frames):
            self.now += self.step
            self.events.extend(self.arm.update(self.now, observation, suppress_attack=suppress_attack))

    def hook(self, **overrides):
        for travel in (.12, .25, .40, .50):
            self.feed(replace(self.guard, wrist_x=self.guard.wrist_x - self.sign * travel, **overrides), 2)

    def upper(self, **overrides):
        for travel, y in ((0, -.25), (0, -.10), (.17, -.25), (.35, -.45), (.55, -.62)):
            self.feed(replace(self.guard, wrist_x=self.guard.wrist_x - self.sign * travel,
                              wrist_y=y, **overrides), 2)

    def check_cycle(self, kind):
        self.feed(self.guard, 8)
        self.assertEqual([(e.kind, e.phase) for e in self.events], [(kind, "extended"), (kind, "returned")])
        self.assertEqual((self.arm.extended, self.arm.completed), (1, 1))
        self.assertEqual(self.arm.techniques[kind], 1)

    def test_left_hook_and_return(self):
        self.hook()
        self.check_cycle("hook")

    def test_right_hook_and_return(self):
        self.teach("right")
        self.hook()
        self.check_cycle("hook")

    def test_left_uppercut_and_return(self):
        self.upper()
        self.check_cycle("uppercut")

    def test_right_uppercut_and_return(self):
        self.teach("right")
        self.upper()
        self.check_cycle("uppercut")

    def test_curved_punches_work_at_ten_and_thirty_fps(self):
        for step in (.1, 1 / 30):
            for kind in ("hook", "uppercut"):
                with self.subTest(step=step, kind=kind):
                    self.teach(step=step)
                    (self.hook if kind == "hook" else self.upper)()
                    self.check_cycle(kind)

    def test_holding_hook_does_not_repeat_or_complete_return(self):
        self.hook()
        self.feed(replace(self.guard, wrist_x=self.guard.wrist_x - .5), 25)
        self.assertEqual([(e.kind, e.phase) for e in self.events], [("hook", "extended")])

    def test_holding_uppercut_does_not_repeat_or_complete_return(self):
        self.upper()
        self.feed(replace(self.guard, wrist_x=-.10, wrist_y=-.62), 25)
        self.assertEqual([(e.kind, e.phase) for e in self.events], [("uppercut", "extended")])

    def test_uppercut_preparation_can_start_below_the_old_attack_band(self):
        self.feed(replace(self.guard, wrist_y=.5, attack_band=False), 3)
        for travel, y in ((.16, .2), (.35, -.2), (.55, -.6)):
            self.feed(replace(self.guard, wrist_x=self.guard.wrist_x - travel, wrist_y=y), 2)
        self.check_cycle("uppercut")

    def test_lowering_then_raising_only_to_guard_is_not_an_uppercut(self):
        for y in (-.2, -.1, -.25, -.45):
            self.feed(replace(self.guard, wrist_y=y), 2)
        self.feed(self.guard, 15)
        self.assertEqual(self.events, [])

    def test_vertical_and_outward_rises_do_not_count_as_uppercuts(self):
        for side in ("left", "right"):
            for direction in (0, -1):
                with self.subTest(side=side, direction=direction):
                    self.teach(side)
                    for travel, y in ((0, -.10), (.15, -.25), (.35, -.45), (.55, -.65)):
                        self.feed(replace(self.guard, wrist_x=self.guard.wrist_x - direction * self.sign * travel,
                                          wrist_y=y), 2)
                    self.feed(self.guard, 8)
                    self.assertEqual(self.events, [])

    def test_horizontal_motion_short_of_center_is_not_a_hook(self):
        for travel in (.12, .26, .36):
            self.feed(replace(self.guard, wrist_x=self.guard.wrist_x - travel), 2)
        self.feed(self.guard, 8)
        self.assertEqual(self.events, [])

    def test_outward_motion_is_not_an_inward_hook(self):
        for travel in (.15, .3, .5):
            self.feed(replace(self.guard, wrist_x=self.guard.wrist_x + travel), 2)
        self.assertEqual(self.events, [])

    def test_open_palm_motion_does_not_become_a_hook_when_closed(self):
        self.hook(fist_score=0, open_hand=True)
        self.feed(replace(self.guard, wrist_x=self.guard.wrist_x - .5), 8)
        self.assertEqual(self.events, [])

    def test_extended_arm_sideways_motion_is_not_a_hook(self):
        self.hook(angle=170)
        self.assertEqual(self.events, [])

    def test_large_forward_approach_keeps_existing_straight_punch(self):
        self.feed(replace(self.full, angle=100, wrist_x=0), 3)
        self.assertEqual([(e.kind, e.phase) for e in self.events], [("straight", "extended")])

    def test_dipping_before_a_forward_punch_does_not_block_the_straight(self):
        for side in ("left", "right"):
            with self.subTest(side=side):
                self.teach(side)
                self.feed(replace(self.guard, wrist_y=self.guard.wrist_y + .18), 3)
                self.feed(replace(self.full, angle=110, wrist_x=self.guard.wrist_x - self.sign * .06), 3)
                self.check_cycle("straight")

    def test_a_bent_cross_body_sweep_can_approach_the_camera_and_still_be_a_hook(self):
        for side in ("left", "right"):
            with self.subTest(side=side):
                self.teach(side)
                for travel, depth in ((.12, .22), (.31, .65), (.50, .78)):
                    self.feed(replace(self.guard, angle=110, wrist_x=self.guard.wrist_x - self.sign * travel,
                                      hand_scale=.2 + .25 * depth, hand_extent=.3 + .4 * depth), 2)
                self.check_cycle("hook")

    def test_shallow_initial_rise_of_uppercut_is_not_taken_as_a_hook(self):
        for side in ("left", "right"):
            with self.subTest(side=side):
                self.teach(side)
                for travel, y in ((0, -.29), (.18, -.34), (.49, -.46), (.56, -.64)):
                    self.feed(replace(self.guard, wrist_x=self.guard.wrist_x - self.sign * travel, wrist_y=y), 2)
                self.check_cycle("uppercut")

    def test_one_hit_cannot_be_reclassified_before_return(self):
        self.hook()
        self.upper()
        self.assertEqual([e.kind for e in self.events if e.phase == "extended"], ["hook"])

    def test_a_pending_straight_does_not_turn_into_a_hit_during_or_right_after_a_dodge(self):
        self.feed(replace(self.guard, hand_scale=.29, hand_extent=.47))
        self.assertEqual(self.arm.state, "EXTENDING")
        self.feed(self.full, 3, suppress_attack=True)
        self.feed(self.full, 2)
        self.assertEqual(self.events, [])
        self.feed(self.guard, 8)
        self.feed(self.full)
        self.check_cycle("straight")

    def test_body_motion_during_dodge_cannot_leave_a_hook_path_behind(self):
        for travel in (.12, .25, .50):
            displaced = replace(self.guard, wrist_x=self.guard.wrist_x - travel)
            self.feed(displaced, 2, suppress_attack=True)
        self.assertFalse(self.arm.motion.samples)
        self.feed(displaced, 3)
        self.assertEqual(self.events, [])

    def test_a_guarded_punch_can_counter_immediately_after_a_dodge(self):
        self.feed(self.guard, 8, suppress_attack=True)
        self.assertEqual(self.arm.state, "READY")
        self.feed(self.full)
        self.assertEqual([e.phase for e in self.events], ["extended"])

    def test_a_punch_that_already_hit_can_return_during_a_dodge(self):
        for kind in ("straight", "hook"):
            with self.subTest(kind=kind):
                self.teach()
                if kind == "hook":
                    self.hook()
                else:
                    self.feed(self.full, 3)
                self.feed(self.guard, 8, suppress_attack=True)
                self.assertEqual([(e.kind, e.phase) for e in self.events], [(kind, "extended"), (kind, "returned")])
                self.assertFalse(self.arm.motion.samples)

    def test_tracking_loss_breaks_a_curved_cycle_without_fake_return(self):
        self.hook()
        self.feed(None, 9)
        self.feed(self.guard, 6)
        self.assertEqual((self.arm.extended, self.arm.completed), (1, 0))
        self.hook()
        self.feed(self.guard, 8)
        self.assertEqual((self.arm.extended, self.arm.completed), (2, 1))

    def test_hand_only_tracking_can_recognize_a_hook(self):
        self.hook(arm_tracked=False, angle=0, reach=0, forward=0)
        self.check_cycle("hook")

    def test_pose_wrist_can_bridge_brief_hand_model_loss_for_both_hooks(self):
        for side in ("left", "right"):
            self.teach(side)
            self.hook(hand_scale=0, hand_extent=0, fist_score=0)
            self.feed(self.guard, 8)
            self.assertEqual([(e.kind, e.phase) for e in self.events], [("hook", "extended"), ("hook", "returned")])

    def test_pose_wrist_can_bridge_hand_model_loss_for_uppercut(self):
        self.upper(hand_scale=0, hand_extent=0, fist_score=0)
        self.feed(self.guard, 8)
        self.assertEqual([(e.kind, e.phase) for e in self.events], [("uppercut", "extended"), ("uppercut", "returned")])

    def test_lost_hand_during_straight_cannot_fake_return_even_with_pose_coordinates(self):
        self.feed(self.full, 3)
        self.feed(replace(self.full, hand_scale=0, hand_extent=0, fist_score=0), 10)
        self.feed(self.guard, 8)
        self.assertEqual((self.arm.extended, self.arm.completed), (1, 0))

    def test_continuing_upper_extension_is_not_a_return(self):
        self.upper()
        self.feed(replace(self.guard, wrist_x=-.15, wrist_y=-.70), 4)
        self.feed(replace(self.guard, wrist_x=-.20, wrist_y=-.74), 4)
        self.assertEqual([(e.kind, e.phase) for e in self.events], [("uppercut", "extended")])

    def test_horizontal_hook_allows_a_small_vertical_drift(self):
        for travel in (.10, .18, .26, .5):
            self.feed(replace(self.guard, wrist_x=self.guard.wrist_x - travel,
                              wrist_y=self.guard.wrist_y - min(.16, travel * .6)), 2)
        self.check_cycle("hook")

    def test_recalibration_clears_old_motion_history(self):
        self.feed(replace(self.guard, wrist_x=self.guard.wrist_x - .2), 2)
        self.arm.prepare_extension_reference(self.now)
        self.assertEqual(list(self.arm.motion.samples), [])
        self.assertEqual(self.arm.kind, "straight")

    def test_returned_guard_after_reference_anchors_curved_motion_only(self):
        original = self.arm.baseline
        self.arm.request_extension_reference()
        self.feed(self.full, 20)
        self.guard = replace(self.guard, wrist_y=self.guard.wrist_y + .26)
        self.feed(self.guard, 12)
        self.assertEqual(self.arm.baseline.wrist_y, self.guard.wrist_y)
        self.assertEqual(replace(self.arm.baseline, wrist_y=original.wrist_y), original)
        self.hook()
        self.check_cycle("hook")

    def test_upper_preparation_does_not_move_guard_anchor(self):
        original = self.arm.baseline
        self.feed(replace(self.guard, wrist_y=self.guard.wrist_y + .26), 4)
        self.assertEqual(self.arm.baseline, original)
        for travel, y in ((.15, -.3), (.35, -.45), (.55, -.62)):
            self.feed(replace(self.guard, wrist_x=self.guard.wrist_x - travel, wrist_y=y), 2)
        self.check_cycle("uppercut")


class CurvedGameTests(unittest.TestCase):
    def test_all_six_keyboard_attacks_use_real_detector_and_delivery(self):
        keyboard, session, now = KeyboardInput(10), SandbagSession(), 10
        for side, kind in (("right", "straight"), ("left", "straight"), ("left", "hook"),
                           ("right", "hook"), ("left", "uppercut"), ("right", "uppercut")):
            key = side if kind == "straight" else side + "_" + kind
            for held in ({key: True}, {}):
                for _ in range(35):
                    now += .02
                    for event in keyboard.update(now, .02, held):
                        dispatch_punch(session, PunchDelivery(event, now), now, 9, 100)
        self.assertEqual(session.hits, {"left": 3, "right": 3})
        self.assertEqual(session.returns, {"left": 3, "right": 3})
        self.assertEqual(session.by_kind, {side: {kind: 1 for kind in ("straight", "hook", "uppercut")} for side in ("left", "right")})

    def test_replayed_hook_and_mismatched_return_do_not_change_counts(self):
        session = SandbagSession()
        event = PunchEvent("left", "extended", 10, 1, "hook")
        self.assertTrue(session.consume(event))
        self.assertFalse(session.consume(event))
        session.consume(PunchEvent("left", "returned", 10.1, 1, "uppercut"))
        self.assertEqual(session.returns["left"], 0)
        session.consume(PunchEvent("left", "returned", 10.2, 1, "hook"))
        self.assertEqual((session.hits["left"], session.returns["left"]), (1, 1))

    def test_animation_keeps_each_hand_attack_kind(self):
        animation = BoxingAnimation()
        animation.hit("left", 10, "hook")
        animation.hit("right", 10.04, "uppercut")
        self.assertEqual(animation.hit_kinds, {"left": "hook", "right": "uppercut"})

    def test_hooks_arc_from_each_side_and_uppercut_rises_from_below(self):
        for side, sign in (("left", -1), ("right", 1)):
            rest, target = (349 + sign * 160, 520), (349 + sign * 24, 321)
            straight = player_glove_pose(side, "straight", .5, rest, target)[0]
            hook = player_glove_pose(side, "hook", .5, rest, target)[0]
            upper = player_glove_pose(side, "uppercut", .5, rest, target)[0]
            self.assertGreater((hook[0] - straight[0]) * sign, 30)
            self.assertGreater(upper[1], straight[1])


if __name__ == "__main__":
    unittest.main()
