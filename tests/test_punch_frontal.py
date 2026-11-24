"""정면에서 팔 관절 추정이 역전되거나 가려지는 경우를 검증한다."""

from dataclasses import replace
import unittest

from punch_detector import ArmObservation, ArmPunchDetector
from test_punch_calibration import CONFIG


GUARD = ArmObservation(105, .82, .4, .12, .95, hand_extent=.25)
FULL = ArmObservation(75, .65, .3, .60, 0, hand_extent=.85)


def position(fraction, **overrides):
    values = {field: getattr(GUARD, field) + fraction * (getattr(FULL, field) - getattr(GUARD, field))
              for field in ("angle", "reach", "forward", "hand_scale", "hand_extent", "fist_score")}
    return replace(ArmObservation(**values), **overrides)


class FrontalTests(unittest.TestCase):
    def setUp(self):
        self.arm, self.now = ArmPunchDetector("left", CONFIG), 0
        self.feed(GUARD, 8)

    def feed(self, observation, frames=1):
        for _ in range(frames):
            self.now += .05
            self.arm.update(self.now, observation)

    def teach(self, full=FULL):
        self.arm.request_extension_reference()
        self.feed(full, 8)
        self.assertEqual(self.arm.reference_mode, "HAND_APPROACH")
        self.feed(GUARD, 6)
        self.assertEqual(self.arm.state, "READY")

    def test_inverted_elbow_angle_counts_extension_and_return(self):
        self.teach()
        self.feed(position(.3), 1)
        self.feed(FULL, 2)
        self.feed(position(.4), 2)
        self.feed(GUARD, 5)
        self.assertEqual((self.arm.extended, self.arm.completed), (1, 1))

    def test_relaxed_frontal_extension_counts_at_65_percent_and_returns_once(self):
        self.teach()
        self.feed(position(.65), 3)
        self.assertEqual((self.arm.extended, self.arm.completed), (1, 0))
        self.feed(position(.65), 6)
        self.feed(GUARD, 5)
        self.assertEqual((self.arm.extended, self.arm.completed), (1, 1))

    def test_frontal_motion_below_relaxed_threshold_is_not_a_punch(self):
        self.teach()
        self.feed(position(.55), 3)
        self.feed(GUARD, 5)
        self.assertEqual((self.arm.extended, self.arm.completed), (0, 0))

    def test_hidden_elbow_can_teach_and_complete_cycle(self):
        hidden = replace(FULL, angle=0, reach=0, forward=0, arm_tracked=False)
        self.teach(hidden)
        self.feed(hidden, 3)
        self.feed(GUARD, 5)
        self.assertEqual((self.arm.extended, self.arm.completed), (1, 1))

    def test_width_growth_without_extent_growth_cannot_count(self):
        self.teach()
        self.feed(replace(GUARD, hand_scale=FULL.hand_scale), 5)
        self.feed(GUARD, 5)
        self.assertEqual((self.arm.extended, self.arm.completed), (0, 0))

    def test_extent_growth_without_width_growth_cannot_count(self):
        self.teach()
        self.feed(replace(GUARD, hand_extent=FULL.hand_extent), 5)
        self.feed(GUARD, 5)
        self.assertEqual(self.arm.extended, 0)

    def test_lost_hand_does_not_count_as_return(self):
        self.teach()
        self.feed(FULL, 3)
        self.feed(replace(GUARD, hand_scale=0, hand_extent=0, fist_score=0), 10)
        self.feed(GUARD, 5)
        self.assertEqual((self.arm.extended, self.arm.completed), (1, 0))
        self.assertEqual(self.arm.interrupted, 1)

    def test_holding_extension_does_not_repeat(self):
        self.teach()
        self.feed(FULL, 20)
        self.assertEqual((self.arm.extended, self.arm.completed), (1, 0))
        self.feed(GUARD, 5)
        self.assertEqual(self.arm.completed, 1)

    def test_open_palm_cancels_instead_of_completing(self):
        self.teach()
        self.feed(FULL, 2)
        self.feed(replace(GUARD, open_hand=True, fist_score=0), 3)
        self.assertEqual(self.arm.completed, 0)

    def test_approach_mode_wins_over_unreliable_positive_arm_span(self):
        self.teach(replace(FULL, angle=145, reach=.95))

    def test_width_only_change_cannot_be_taught_as_front_reference(self):
        self.arm.request_extension_reference()
        self.feed(replace(GUARD, hand_scale=.60), 8)
        self.assertIsNone(self.arm.extension_reference)


if __name__ == "__main__":
    unittest.main()
