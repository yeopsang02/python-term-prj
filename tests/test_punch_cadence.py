"""회수 직후 다시 뻗는 연타를 실제 검출 상태 머신으로 검사한다."""

from dataclasses import replace
import math
import unittest

from punch_detector import ArmObservation, ArmPunchDetector, PunchConfig


GUARD = ArmObservation(95, .70, .30, .20, .95, hand_extent=.30)
ARM_FULL = ArmObservation(165, .98, .80, .28, .95, hand_extent=.36)
FRONT_FULL = ArmObservation(80, .65, .30, .60, .95, hand_extent=.90)


class CadenceTests(unittest.TestCase):
    def teach(self, full, dt=1 / 16):
        self.now, self.dt, self.events = 0.0, dt, []
        self.full = full
        self.arm = ArmPunchDetector("right", replace(PunchConfig(),
            calibration_seconds=.15, calibration_samples=3,
            reference_seconds=.15, reference_samples=3))
        self.feed(GUARD, 12)
        self.arm.request_extension_reference()
        self.feed(full, 12)
        self.feed(GUARD, 12)
        self.assertEqual(self.arm.state, "READY")

    def feed(self, observation, frames=1):
        for _ in range(frames):
            self.now += self.dt
            self.events.extend(self.arm.update(self.now, observation))

    def position(self, fraction):
        return ArmObservation(**{field: getattr(GUARD, field) + fraction * (
            getattr(self.full, field) - getattr(GUARD, field))
            for field in ("angle", "reach", "forward", "hand_scale", "fist_score", "hand_extent")})

    def punch_and_return(self):
        self.feed(self.position(.4))
        self.feed(self.full, 2)
        self.feed(self.position(.4))
        self.feed(GUARD, math.ceil(self.arm.config.return_hold_seconds / self.dt) + 1)

    def test_repeated_jabs_immediately_after_confirmed_return(self):
        for full in (ARM_FULL, FRONT_FULL):
            for dt in (1 / 16, 1 / 32):
                with self.subTest(full=full, fps=1 / dt):
                    self.teach(full, dt)
                    for _ in range(4):
                        self.punch_and_return()
                    self.assertEqual((self.arm.extended, self.arm.completed), (4, 4))
                    self.assertEqual([event.phase for event in self.events],
                                     ["extended", "returned"] * 4)

    def test_confirmed_fist_return_is_already_ready(self):
        self.teach(FRONT_FULL)
        self.punch_and_return()
        self.assertEqual(self.arm.completed, 1)
        self.assertEqual(self.arm.state, "READY")

    def test_partial_retraction_cannot_create_a_second_hit(self):
        self.teach(FRONT_FULL)
        self.feed(self.full, 2)
        for _ in range(4):
            self.feed(self.position(.4), 2)
            self.feed(self.full, 2)
        self.assertEqual((self.arm.extended, self.arm.completed), (1, 0))

    def test_one_guard_frame_does_not_rearm(self):
        self.teach(FRONT_FULL)
        self.feed(self.full, 2)
        self.feed(GUARD)
        self.feed(self.full, 8)
        self.assertEqual((self.arm.extended, self.arm.completed), (1, 0))

    def test_return_without_recent_fist_still_requires_guard_confirmation(self):
        self.teach(FRONT_FULL)
        self.feed(self.full, 2)
        self.feed(replace(self.full, fist_score=0), 8)
        self.feed(replace(GUARD, fist_score=0), 4)
        self.assertEqual(self.arm.completed, 1)
        self.assertEqual(self.arm.state, "WAIT_GUARD")
        self.feed(replace(self.full, fist_score=0), 8)
        self.assertEqual(self.arm.extended, 1)

    def test_tracking_loss_does_not_bypass_guard_recovery(self):
        self.teach(FRONT_FULL)
        self.punch_and_return()
        self.feed(None, 8)
        self.feed(self.full, 4)
        self.assertEqual(self.arm.state, "WAIT_GUARD")
        self.assertEqual((self.arm.extended, self.arm.completed), (1, 1))


if __name__ == "__main__":
    unittest.main()
