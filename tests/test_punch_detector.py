"""합성 수치로 중복 집계, 양팔 분리, 추적 단절을 검증한다."""

from dataclasses import replace
import unittest

from punch_detector import ArmObservation, BilateralPunchDetector, PunchConfig


GUARD = ArmObservation(95, 0.70, 0.30, 0.20, 0.95)
OUT = ArmObservation(125, 0.84, 0.50, 0.23, 0.95)
FULL = ArmObservation(165, 0.98, 0.80, 0.28, 0.95)
BACK = ArmObservation(120, 0.80, 0.40, 0.22, 0.95)


class PunchSequenceTests(unittest.TestCase):
    def setUp(self):
        self.detector = BilateralPunchDetector(PunchConfig(calibration_seconds=0.2, calibration_samples=3))
        self.now = 0.0
        self.events = []
        self.feed(GUARD, GUARD, 12)
        for arm in self.detector.arms.values():
            self.assertEqual(arm.state, "NEEDS_EXTENSION")
            arm.request_extension_reference()
        self.feed(FULL, FULL, 20)
        self.feed(GUARD, GUARD, 12)
        self.assertTrue(all(arm.state == "READY" for arm in self.detector.arms.values()))

    def feed(self, left, right=GUARD, frames=1):
        for _ in range(frames):
            self.now += 0.05
            self.events.extend(self.detector.update(self.now, {"left": left, "right": right}))

    def cycle(self, side="left"):
        for observation, frames in ((OUT, 2), (FULL, 3), (BACK, 2), (GUARD, 6)):
            self.feed(observation if side == "left" else GUARD,
                      observation if side == "right" else GUARD, frames)

    def test_left_extension_and_return_once(self):
        self.cycle("left")
        left, right = self.detector.arms["left"], self.detector.arms["right"]
        self.assertEqual((left.extended, left.completed), (1, 1))
        self.assertEqual((right.extended, right.completed), (0, 0))
        self.assertEqual([(e.side, e.phase) for e in self.events], [("left", "extended"), ("left", "returned")])

    def test_right_extension_and_return_once(self):
        self.cycle("right")
        self.assertEqual(self.detector.arms["right"].completed, 1)
        self.assertEqual(self.detector.arms["left"].completed, 0)

    def test_gradual_start_inside_guard_tolerance_is_not_cancelled(self):
        early = ArmObservation(109, .77, .4, .22, .95)
        self.feed(early, frames=3)
        self.feed(OUT, frames=2)
        self.feed(FULL, frames=3)
        self.feed(BACK, frames=2)
        self.feed(GUARD, frames=6)
        self.assertEqual(self.detector.arms["left"].completed, 1)

    def test_alternating_hands_keep_independent_counts(self):
        for side in ("left", "right", "left", "right"):
            self.cycle(side)
        self.assertEqual([arm.completed for arm in self.detector.arms.values()], [2, 2])

    def test_simultaneous_jab_and_cross_only_send_one_hit(self):
        self.feed(OUT, OUT, 2)
        self.feed(FULL, FULL, 4)
        self.assertEqual([(e.side, e.phase) for e in self.events], [("right", "extended")])
        self.assertEqual(self.detector.arms["left"].extended, 0)

    def test_the_stronger_arm_wins_when_both_leave_guard_on_the_same_frame(self):
        self.feed(FULL, OUT)
        self.feed(FULL, FULL, 4)
        self.assertEqual([(e.side, e.phase) for e in self.events], [("left", "extended")])

    def test_blocked_punch_is_not_replayed_after_the_other_hand_returns(self):
        self.feed(GUARD, FULL, 3)
        self.feed(FULL, FULL, 4)
        self.feed(FULL, GUARD, 8)
        self.assertEqual([(e.side, e.phase) for e in self.events], [("right", "extended"), ("right", "returned")])
        self.feed(GUARD, GUARD, 8)
        self.cycle("left")
        self.assertEqual([(e.side, e.phase) for e in self.events[-2:]], [("left", "extended"), ("left", "returned")])

    def test_opposite_hand_can_attack_on_the_frame_that_finishes_recovery(self):
        self.feed(GUARD, FULL, 3)
        self.feed(GUARD, GUARD)
        self.now += .005  # 다음 프레임에서 가드 확인 시간 0.05초를 넘긴다.
        self.feed(FULL, GUARD)
        returned, counter = self.events[-2:]
        self.assertEqual((returned.side, returned.phase), ("right", "returned"))
        self.assertEqual((counter.side, counter.phase), ("left", "extended"))
        self.assertEqual(counter.timestamp, returned.timestamp)

    def test_tracking_loss_on_the_active_hand_does_not_lock_the_other_hand(self):
        self.feed(FULL, frames=3)
        self.feed(None, GUARD, 9)
        self.feed(None, FULL, 3)
        self.assertEqual([(e.side, e.phase) for e in self.events], [("left", "extended"), ("right", "extended")])

    def test_static_guard_is_not_a_punch(self):
        self.feed(GUARD, GUARD, 100)
        self.assertEqual(self.events, [])

    def test_holding_extended_does_not_repeat(self):
        self.feed(OUT, frames=2)
        self.feed(FULL, frames=80)
        left = self.detector.arms["left"]
        self.assertEqual((left.extended, left.completed), (1, 0))
        self.assertEqual([event.phase for event in self.events], ["extended"])

    def test_return_without_full_extension_is_not_counted(self):
        self.feed(OUT, frames=2)
        self.feed(GUARD, frames=8)
        self.assertEqual(self.detector.arms["left"].completed, 0)
        self.assertEqual(self.detector.arms["left"].extended, 0)

    def test_open_palm_is_not_counted(self):
        for observation, frames in ((OUT, 2), (FULL, 3), (BACK, 2), (GUARD, 6)):
            self.feed(replace(observation, fist_score=0, open_hand=True), frames=frames)
        self.assertEqual(self.events, [])

    def test_brief_missing_fist_at_extension_is_tolerated(self):
        self.feed(OUT, frames=2)
        self.feed(replace(FULL, fist_score=0, hand_scale=0), frames=2)
        self.feed(BACK, frames=2)
        self.feed(GUARD, frames=6)
        self.assertEqual(self.detector.arms["left"].completed, 1)

    def test_tracking_loss_does_not_complete_a_cycle(self):
        self.feed(OUT, frames=2)
        self.feed(FULL, frames=3)
        self.feed(None, frames=8)
        self.feed(FULL, frames=3)
        self.feed(GUARD, frames=8)
        self.assertEqual((self.detector.arms["left"].extended, self.detector.arms["left"].completed), (1, 0))
        self.cycle()
        self.assertEqual((self.detector.arms["left"].extended, self.detector.arms["left"].completed), (2, 1))

    def test_fist_is_latched_during_slow_extension(self):
        self.feed(OUT, frames=2)
        self.feed(replace(OUT, fist_score=0, hand_scale=0), frames=10)
        self.feed(replace(FULL, fist_score=0, hand_scale=0), frames=3)
        self.feed(BACK, frames=2)
        self.feed(GUARD, frames=6)
        self.assertEqual(self.detector.arms["left"].completed, 1)

    def test_explicit_open_palm_interrupts_an_active_cycle(self):
        self.feed(OUT, frames=2)
        self.feed(replace(FULL, fist_score=0, open_hand=True), frames=3)
        self.feed(GUARD, frames=6)
        self.assertEqual(self.detector.arms["left"].completed, 0)

    def test_long_frame_gap_does_not_bridge_a_punch(self):
        self.feed(OUT, frames=2)
        self.now += 1.0
        self.feed(FULL, frames=3)
        self.feed(GUARD, frames=8)
        self.assertEqual(self.events, [])

    def test_duplicate_timestamp_is_ignored(self):
        self.detector.update(self.now, {"left": FULL, "right": FULL})
        self.assertEqual(self.events, [])
        self.assertEqual(self.detector.arms["left"].state, "READY")

    def test_depth_or_hand_size_change_alone_is_not_a_punch(self):
        self.feed(replace(GUARD, forward=1.5, hand_scale=0.8), frames=30)
        self.assertEqual(self.events, [])

    def test_lowering_arm_and_nan_inputs_are_rejected(self):
        self.feed(replace(FULL, attack_band=False), frames=3)
        self.feed(replace(FULL, angle=float("nan")), frames=3)
        self.assertEqual(self.events, [])

    def test_reset_requires_new_calibration_and_clears_counts(self):
        self.cycle()
        replacement = BilateralPunchDetector()
        self.assertEqual(replacement.arms["left"].state, "CALIBRATING")
        self.assertEqual(replacement.arms["left"].completed, 0)


if __name__ == "__main__":
    unittest.main()
