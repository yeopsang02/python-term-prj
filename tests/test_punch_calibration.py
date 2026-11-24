"""개인별 가드/뻗은 자세 두 지점 보정의 실제 동작 조건을 검증한다."""

from dataclasses import replace
import unittest

from punch_detector import ArmObservation, ArmPunchDetector, BilateralPunchDetector, PunchConfig


GUARD = ArmObservation(65, .55, .25, .20, .95)
FRONT_FULL = ArmObservation(106, .79, .47, .34, .95)
CONFIG = PunchConfig(calibration_seconds=.15, calibration_samples=3,
                     reference_seconds=.15, reference_samples=3,
                     rearm_seconds=.05, return_hold_seconds=.05)


def between(fraction):
    return ArmObservation(*(getattr(GUARD, field) + fraction * (getattr(FRONT_FULL, field) - getattr(GUARD, field))
                            for field in ("angle", "reach", "forward", "hand_scale", "fist_score")))


class CalibrationTests(unittest.TestCase):
    def setUp(self):
        self.arm = ArmPunchDetector("left", CONFIG)
        self.now, self.events = 0.0, []
        self.feed(GUARD, 8)

    def feed(self, observation, frames=1):
        for _ in range(frames):
            self.now += .05
            self.events.extend(self.arm.update(self.now, observation))

    def teach(self):
        self.assertTrue(self.arm.request_extension_reference())
        self.feed(FRONT_FULL, 8)
        self.assertIsNotNone(self.arm.extension_reference)
        self.feed(GUARD, 6)
        self.assertEqual(self.arm.state, "READY")

    def test_guard_alone_cannot_start_before_end_pose_is_taught(self):
        self.assertEqual(self.arm.state, "NEEDS_EXTENSION")
        self.feed(FRONT_FULL, 8)
        self.feed(GUARD, 6)
        self.assertEqual((self.arm.extended, self.arm.completed), (0, 0))

    def test_cannot_teach_extension_before_guard(self):
        arm = ArmPunchDetector("right", CONFIG)
        self.assertFalse(arm.request_extension_reference())
        self.assertEqual(arm.state, "CALIBRATING")

    def test_low_projected_angle_can_complete_a_personal_cycle(self):
        self.teach()
        self.feed(between(.30), 2)
        self.feed(between(.85), 2)
        self.feed(between(.40), 2)
        self.feed(GUARD, 5)
        self.assertLess(FRONT_FULL.angle, 130)
        self.assertEqual((self.arm.extended, self.arm.completed), (1, 1))

    def test_relaxed_arm_extension_counts_at_65_percent_and_returns_once(self):
        self.teach()
        self.feed(between(.65), 3)
        self.assertEqual((self.arm.extended, self.arm.completed), (1, 0))
        self.feed(between(.65), 6)
        self.feed(GUARD, 5)
        self.assertEqual((self.arm.extended, self.arm.completed), (1, 1))

    def test_arm_motion_below_relaxed_threshold_is_not_a_punch(self):
        self.teach()
        self.feed(between(.55), 3)
        self.feed(GUARD, 5)
        self.assertEqual((self.arm.extended, self.arm.completed), (0, 0))

    def test_teaching_does_not_count_as_a_punch(self):
        self.teach()
        self.assertEqual(self.events, [])
        self.assertEqual((self.arm.extended, self.arm.completed), (0, 0))

    def test_guard_is_zero_and_end_pose_is_one(self):
        self.teach()
        self.assertAlmostEqual(self.arm._score(GUARD), 0)
        self.assertAlmostEqual(self.arm._score(FRONT_FULL), 1)
        self.assertAlmostEqual(self.arm._score(between(.5)), .5)

    def test_too_similar_reference_keeps_waiting_for_a_real_extension(self):
        self.arm.request_extension_reference()
        self.feed(GUARD, 8)
        self.assertIsNone(self.arm.extension_reference)
        self.assertEqual(self.arm.state, "CAPTURING_EXTENSION")
        self.feed(FRONT_FULL, 8)
        self.assertIsNotNone(self.arm.extension_reference)

    def test_hand_growth_alone_cannot_create_an_extension_reference(self):
        self.arm.request_extension_reference()
        self.feed(replace(GUARD, hand_scale=.8, forward=1.0), 8)
        self.assertIsNone(self.arm.extension_reference)

    def test_missing_hand_at_peak_keeps_arm_motion_score(self):
        self.teach()
        self.feed(between(.3), 2)
        self.feed(replace(FRONT_FULL, hand_scale=0, fist_score=0), 2)
        self.feed(GUARD, 5)
        self.assertEqual((self.arm.extended, self.arm.completed), (1, 1))

    def test_single_observed_peak_is_not_lost_at_low_fps(self):
        self.teach()
        self.feed(FRONT_FULL, 1)
        self.feed(GUARD, 5)
        self.assertEqual((self.arm.extended, self.arm.completed), (1, 1))

    def test_missing_hand_does_not_fake_return_while_arm_stays_out(self):
        self.teach()
        self.feed(FRONT_FULL, 2)
        self.feed(replace(FRONT_FULL, hand_scale=0, fist_score=0), 8)
        self.assertEqual((self.arm.extended, self.arm.completed), (1, 0))

    def test_each_arm_requires_its_own_reference(self):
        detector = BilateralPunchDetector(CONFIG)
        now = 0.0

        def feed(left, right, frames):
            nonlocal now
            for _ in range(frames):
                now += .05
                detector.update(now, {"left": left, "right": right})

        feed(GUARD, GUARD, 8)
        detector.arms["left"].request_extension_reference()
        feed(FRONT_FULL, GUARD, 8)
        feed(GUARD, GUARD, 6)
        feed(FRONT_FULL, FRONT_FULL, 3)
        feed(GUARD, GUARD, 5)
        self.assertEqual(detector.arms["left"].completed, 1)
        self.assertEqual(detector.arms["right"].completed, 0)
        self.assertIsNone(detector.arms["right"].extension_reference)


if __name__ == "__main__":
    unittest.main()
