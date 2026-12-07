"""회피 모션은 인식 신호로 한 번 시작하며 웹캠 좌표·속도로 변하지 않는다."""

from dataclasses import replace
import unittest

from dodge_detector import DodgeStatus
from evasion_animation import (DUCK_PEAK, DUCK_SECONDS, WEAVE_CENTER, WEAVE_ENTER, WEAVE_EXIT,
                               WEAVE_SECONDS, EVASION_PLAYBACK_RATE, EvasionPose, PresetEvasion)
from defense_practice import defense_sample
from guard_detector import GuardStatus


def status(kind=None, side="left", **values):
    base = DodgeStatus("CENTER", 0, 1, {}, True)
    if kind == "duck":
        base = replace(base, state=side.upper(), active=True)
    elif kind == "weave":
        base = replace(base, active=True, weaving=True, weave_origin="left" if side == "right" else "right")
    return replace(base, **values)


class PresetEvasionTests(unittest.TestCase):
    def test_duck_and_weave_keep_normal_speed_through_the_whole_clip(self):
        duck, weave = PresetEvasion(), PresetEvasion()
        duck.update(0, status("duck"))
        weave.update(0, status("weave", "right"))
        self.assertAlmostEqual(duck.sample(DUCK_PEAK).duck, .36)
        self.assertTrue(duck.sample(DUCK_SECONDS * .8).active)
        self.assertFalse(duck.sample(DUCK_SECONDS).active)
        self.assertLess(WEAVE_ENTER, .2)
        self.assertAlmostEqual(WEAVE_CENTER, .4224 / EVASION_PLAYBACK_RATE)
        self.assertTrue(weave.sample(WEAVE_SECONDS * .8).active)
        self.assertFalse(weave.sample(WEAVE_SECONDS).active)
        pose, velocity, _ = weave.kinematics(WEAVE_CENTER)
        self.assertAlmostEqual(pose.duck, .42)
        self.assertAlmostEqual(velocity[0], 1.90 * EVASION_PLAYBACK_RATE)

    def test_velocity_and_acceleration_are_continuous_at_all_clip_joins(self):
        epsilon = 1e-6
        for kind in ("duck", "weave"):
            motion = PresetEvasion()
            motion.update(0, status(kind, "right"))
            for key in motion.keys:
                before, velocity_before, acceleration_before = motion.kinematics(key.time - epsilon)
                after, velocity_after, acceleration_after = motion.kinematics(key.time + epsilon)
                for a, b in zip((before.lateral, before.duck, before.roll), (after.lateral, after.duck, after.roll)):
                    self.assertLess(abs(a - b), .001)
                self.assertLess(max(abs(a - b) for a, b in zip(velocity_before, velocity_after)), .001)
                self.assertLess(max(abs(a - b) for a, b in zip(acceleration_before, acceleration_after)),
                                .05 * EVASION_PLAYBACK_RATE ** 3)

    def test_duck_to_weave_preserves_velocity_and_acceleration_and_stays_bounded(self):
        for age in (.04, .1, .16, .22, .28, .4, .55):
            motion = PresetEvasion()
            motion.update(0, status("duck", "left"))
            before, velocity, acceleration = motion.kinematics(age)
            motion.update(age, status("weave", "right"))
            after, next_velocity, next_acceleration = motion.kinematics(age)
            self.assertEqual((before.lateral, before.duck, before.roll), (after.lateral, after.duck, after.roll))
            for a, b in zip(velocity, next_velocity):
                self.assertAlmostEqual(a, b)
            for a, b in zip(acceleration, next_acceleration):
                self.assertAlmostEqual(a, b)
            for frame in range(int(WEAVE_SECONDS * 100) + 2):
                pose = motion.sample(age + frame / 100)
                self.assertLessEqual(abs(pose.lateral), .5)
                self.assertTrue(-1e-8 <= pose.duck < .55)

    def test_duck_has_no_frozen_hold_at_the_bottom(self):
        motion = PresetEvasion()
        motion.update(0, status("duck"))
        at_peak = motion.sample(DUCK_PEAK)
        self.assertLess(motion.sample(DUCK_PEAK - .03).duck, at_peak.duck)
        self.assertLess(motion.sample(DUCK_PEAK + .03).duck, at_peak.duck)

    def test_unclassified_head_movement_does_not_move_character(self):
        motion = PresetEvasion()
        self.assertEqual(motion.update(0, status(offset=.8, vertical=.6)), EvasionPose())
        self.assertEqual(motion.update(.2, status(active=True, offset=-.7, vertical=.5)), EvasionPose())

    def test_duck_has_same_trajectory_despite_different_camera_coordinates(self):
        near, far = PresetEvasion(), PresetEvasion()
        for frame in range(80):
            now = frame / 60
            self.assertEqual(near.update(now, status("duck", offset=.27, vertical=.13)),
                             far.update(now, status("duck", offset=.85 - frame * .002, vertical=.65)))
        self.assertEqual(near.sample(DUCK_SECONDS + .01), EvasionPose())

    def test_duck_left_and_right_use_mirrored_fixed_depth(self):
        left, right = PresetEvasion(), PresetEvasion()
        left.update(0, status("duck", "left"))
        right.update(0, status("duck", "right"))
        for now in (.08, .16, .25, .40, .60):
            a, b = left.sample(now), right.sample(now)
            self.assertAlmostEqual(a.lateral, -b.lateral)
            self.assertEqual(a.duck, b.duck)
        self.assertAlmostEqual(left.sample(DUCK_PEAK).lateral, -.33)
        self.assertAlmostEqual(left.sample(DUCK_PEAK).duck, .36)

    def test_weave_crosses_low_in_fixed_time_in_both_directions(self):
        for side, sign in (("right", 1), ("left", -1)):
            motion = PresetEvasion()
            motion.update(0, status("weave", side))
            origin = motion.sample(WEAVE_ENTER)
            center = motion.sample(WEAVE_CENTER)
            destination = motion.sample(WEAVE_EXIT)
            self.assertAlmostEqual(origin.lateral, -sign * .32)
            self.assertAlmostEqual(center.lateral, 0)
            self.assertAlmostEqual(center.duck, .42)
            self.assertAlmostEqual(destination.lateral, sign * .32)
            self.assertEqual(motion.sample(WEAVE_SECONDS + .01), EvasionPose())

    def test_standing_early_or_tracking_loss_does_not_cut_animation_short(self):
        for finish in (status(), status(tracked=False)):
            held, released = PresetEvasion(), PresetEvasion()
            held.update(0, status("duck"))
            released.update(0, status("duck"))
            for frame in range(1, 45):
                now = frame / 60
                self.assertEqual(held.update(now, status("duck")), released.update(now, finish))

    def test_holding_one_pose_does_not_loop_and_neutral_rearms(self):
        motion = PresetEvasion()
        for frame in range(150):
            motion.update(frame / 60, status("duck"))
        self.assertEqual(motion.sample(2.5), EvasionPose())
        self.assertEqual(motion.started_at, 0)
        motion.update(2.6, status())
        motion.update(2.8, status())
        motion.update(2.9, status("duck"))
        self.assertAlmostEqual(motion.sample(2.9 + DUCK_PEAK).duck, .36)

    def test_one_frame_tracking_jitter_does_not_restart_a_held_pose(self):
        motion = PresetEvasion()
        motion.update(0, status("duck"))
        motion.update(DUCK_SECONDS + .03, status(tracked=False))
        self.assertEqual(motion.update(DUCK_SECONDS + .05, status("duck")), EvasionPose())
        self.assertEqual(motion.started_at, 0)

    def test_duck_to_weave_starts_from_current_animation_pose(self):
        motion = PresetEvasion()
        motion.update(0, status("duck"))
        motion.update(.22, status("duck"))
        before = motion.sample(.24)
        after = motion.update(.24, status("weave", "right"))
        self.assertEqual((before.lateral, before.duck), (after.lateral, after.duck))
        self.assertEqual((after.kind, after.side), ("weave", "right"))
        self.assertGreater(motion.sample(.24 + WEAVE_EXIT).lateral, 0)

    def test_other_duck_during_weave_is_not_queued_for_later(self):
        motion = PresetEvasion()
        motion.update(0, status("weave", "right"))
        self.assertEqual(motion.update(.2, status("duck", "right")).kind, "weave")
        self.assertEqual(motion.update(WEAVE_SECONDS + .1, status("duck", "right")), EvasionPose())

    def test_visual_animation_does_not_extend_actual_defense(self):
        motion = PresetEvasion()
        motion.update(0, status("duck"))
        neutral = status()
        before = defense_sample(GuardStatus(.2, True), neutral)
        self.assertTrue(motion.update(.2, neutral).active)
        self.assertEqual(defense_sample(GuardStatus(.2, True), neutral), before)
        self.assertFalse(before.evading)

    def test_same_frame_is_stable_and_a_new_controller_starts_neutral(self):
        motion = PresetEvasion()
        motion.update(0, status("weave", "right"))
        first = motion.update(.3, status("weave", "right"))
        self.assertEqual(motion.update(.3, status()), first)
        self.assertEqual(PresetEvasion().update(.3, status()), EvasionPose())


if __name__ == "__main__":
    unittest.main()
