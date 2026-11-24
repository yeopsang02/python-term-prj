"""버튼을 누른 뒤 1초 준비하고 이후 촬영한 끝 자세만 보정하는지 검사한다."""

from dataclasses import replace
import unittest

from punch_detector import ArmObservation, ArmPunchDetector, BilateralPunchDetector, PunchConfig


GUARD = ArmObservation(95, .7, .3, .2, .95)
FULL = ArmObservation(165, .98, .8, .28, .95)
CONFIG = replace(PunchConfig(), calibration_seconds=.15, calibration_samples=3,
                 reference_seconds=.15, reference_samples=3)


class DelayedCalibrationTests(unittest.TestCase):
    def setUp(self):
        self.arm, self.now, self.events = ArmPunchDetector("right", CONFIG), 0.0, []
        self.feed(GUARD, 8)

    def feed(self, observation, frames=1):
        for _ in range(frames):
            self.now += .0625
            self.events.extend(self.arm.update(self.now, observation))

    def at(self, now, observation):
        self.now = now
        self.events.extend(self.arm.update(now, observation))

    def test_wait_discards_preparation_poses_and_starts_at_one_second(self):
        self.assertTrue(self.arm.prepare_extension_reference(10))
        self.assertEqual(self.arm.snapshot().prepare_remaining, 1)
        self.at(10.5, GUARD)
        self.assertAlmostEqual(self.arm.snapshot().prepare_remaining, .5)
        self.at(10.99, FULL)
        self.assertEqual(list(self.arm.reference_samples), [])
        self.assertIsNone(self.arm.extension_reference)
        self.at(11, FULL)
        self.assertEqual(self.arm.state, "CAPTURING_EXTENSION")
        self.assertEqual(self.arm.reference_samples[0][0], 11)
        self.feed(FULL, 4)
        self.assertEqual(self.arm.extension_reference, FULL)
        self.assertEqual(self.events, [])

    def test_guard_calibration_is_still_required_before_scheduling(self):
        arm = ArmPunchDetector("left", CONFIG)
        self.assertFalse(arm.prepare_extension_reference(10))
        self.assertEqual(arm.state, "CALIBRATING")
        self.assertIsNone(arm.reference_due)
        with self.assertRaises(ValueError):
            self.arm.prepare_extension_reference(float("nan"))

    def test_missing_hand_during_preparation_and_at_start_can_recover(self):
        self.arm.prepare_extension_reference(10)
        self.at(10.4, None)
        self.at(10.8, None)
        self.assertEqual(self.arm.state, "PREPARING_EXTENSION")
        self.at(11, None)
        self.assertEqual(self.arm.state, "CAPTURING_EXTENSION")
        self.assertEqual(list(self.arm.reference_samples), [])
        self.at(11.1, FULL)
        self.feed(FULL, 4)
        self.assertIsNotNone(self.arm.extension_reference)
        self.assertEqual(self.arm.interrupted, 0)

    def test_repeated_press_restarts_wait_and_discards_partial_old_capture(self):
        self.arm.prepare_extension_reference(10)
        self.at(11, FULL)
        self.assertEqual(len(self.arm.reference_samples), 1)
        self.arm.prepare_extension_reference(11.1)
        self.at(12, GUARD)
        self.assertEqual(self.arm.state, "PREPARING_EXTENSION")
        self.assertEqual(list(self.arm.reference_samples), [])
        self.at(12.1, FULL)
        self.feed(FULL, 4)
        self.assertEqual(self.arm.extension_reference, FULL)

    def test_left_and_right_have_independent_preparation_deadlines(self):
        detector = BilateralPunchDetector(CONFIG)
        for i in range(8):
            detector.update(i * .0625, {"left": GUARD, "right": GUARD})
        detector.arms["left"].prepare_extension_reference(10)
        detector.arms["right"].prepare_extension_reference(10.4)
        detector.update(11, {"left": FULL, "right": FULL})
        self.assertEqual(detector.arms["left"].state, "CAPTURING_EXTENSION")
        self.assertEqual(detector.arms["right"].state, "PREPARING_EXTENSION")
        self.assertAlmostEqual(detector.snapshot()["right"].prepare_remaining, .4)

    def test_full_reset_drops_the_pending_reference_request(self):
        self.arm.prepare_extension_reference(10)
        replacement = ArmPunchDetector("right", CONFIG)
        replacement.update(11, FULL)
        self.assertIsNone(replacement.reference_due)
        self.assertIsNone(replacement.extension_reference)
        self.assertEqual(replacement.state, "CALIBRATING")

    def test_capture_timestamp_before_deadline_is_not_used_even_if_request_was_dequeued_late(self):
        self.arm.prepare_extension_reference(10.4)
        self.at(10.9, FULL)
        self.at(11.39, FULL)
        self.assertEqual(self.arm.state, "PREPARING_EXTENSION")
        self.assertEqual(list(self.arm.reference_samples), [])
        self.at(11.4, FULL)
        self.assertEqual(self.arm.reference_samples[0][0], 11.4)

    def test_preparing_an_already_ready_arm_cannot_generate_a_hit(self):
        self.arm.request_extension_reference()
        self.feed(FULL, 6)
        self.feed(GUARD, 5)
        self.assertEqual(self.arm.state, "READY")
        self.arm.prepare_extension_reference(self.now + .02)
        self.feed(FULL, 14)
        self.assertEqual(self.arm.state, "PREPARING_EXTENSION")
        self.feed(FULL, 8)
        self.assertIsNotNone(self.arm.extension_reference)
        self.assertEqual((self.arm.extended, self.arm.completed), (0, 0))
        self.assertEqual(self.events, [])


if __name__ == "__main__":
    unittest.main()
