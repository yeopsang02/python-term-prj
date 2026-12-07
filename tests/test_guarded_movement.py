from dataclasses import replace
import unittest

from dodge_detector import DodgeDetector, HeadObservation
from punch_detector import ArmObservation, ArmPunchDetector, PunchConfig


class GuardedMovementTests(unittest.TestCase):
    def setUp(self):
        self.now = 0
        self.head = DodgeDetector()
        self.arm = ArmPunchDetector("right", replace(PunchConfig(), calibration_seconds=.20))
        self.guard = ArmObservation(95, .70, .30, .20, .95, wrist_x=-.45, wrist_y=-.45)
        self.full = replace(self.guard, angle=144, reach=.94, forward=.72)
        self.events = []
        for _ in range(20):
            self.feed(self.guard)
        self.assertTrue(self.arm.request_extension_reference())
        for _ in range(16):
            self.feed(self.full, guarding=False)
        for _ in range(8):
            self.feed(self.guard)
        self.assertEqual(self.arm.state, "READY")

    def feed(self, arm, x=0, y=0, *, guarding=True, side_busy=False):
        self.now += .05
        obs = HeadObservation(320 + x * 200, 200, y=200 + y * 200, frame_height=480)
        self.head.update(self.now, obs, guarding=guarding)
        status = self.head.snapshot()
        self.events.extend(self.arm.update(self.now, arm, suppress_attack=status.attack_blocked, other_arm_active=side_busy))
        return status

    def test_guarded_side_shift_prevents_false_attack_before_duck(self):
        status = self.feed(self.full, x=.15, y=.02)
        self.assertTrue(status.attack_blocked)
        self.assertFalse(status.active)
        self.assertEqual(self.events, [])

    def test_guarded_center_dip_does_not_count_as_an_evasion_or_punch(self):
        for _ in range(8):
            status = self.feed(self.full, y=.13)
            self.assertTrue(status.attack_blocked)
            self.assertFalse(status.active)
        self.assertEqual(self.events, [])

    def test_restored_guard_stays_calibrated_and_can_counter_on_next_frame(self):
        guard, extension = self.arm.baseline, self.arm.extension_reference
        self.feed(self.full, x=.16, y=.06)
        for _ in range(8):
            self.feed(None, x=.33, y=.25)
        self.assertEqual(self.arm.state, "WAIT_GUARD")
        self.assertIs(self.arm.baseline, guard)
        self.assertIs(self.arm.extension_reference, extension)
        self.feed(self.guard, x=.02, y=.01)
        self.assertEqual(self.arm.state, "READY")
        self.feed(self.full, guarding=False)
        self.assertEqual([(event.phase, event.kind) for event in self.events], [("extended", "straight")])

    def test_unconfirmed_guard_does_not_accept_a_displaced_hand_after_evasion(self):
        self.feed(self.full, x=.16)
        self.feed(self.full, x=.02, guarding=False)
        self.assertEqual(self.arm.state, "WAIT_GUARD")
        self.assertEqual(self.events, [])

    def test_other_arm_occupancy_does_not_shorten_guard_rearm(self):
        self.feed(self.full, side_busy=True)
        self.assertEqual(self.arm.state, "WAIT_GUARD")
        self.feed(self.guard, side_busy=True)
        self.assertEqual(self.arm.state, "WAIT_GUARD")
