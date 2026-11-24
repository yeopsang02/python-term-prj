"""위빙 방향의 작은 U자 글러브 동작과 판정에 영향을 주지 않는 복귀를 검사한다."""

from dataclasses import replace
import unittest

from boxing_scene import BoxingAnimation, WeaveViewPose, weave_view_pose
from dodge_detector import DodgeStatus
from defense_practice import defense_sample
from guard_detector import GuardStatus


class WeaveMotionTests(unittest.TestCase):
    def status(self, origin="left", offset=0):
        return DodgeStatus("CENTER", offset, 1, {}, True, .22, True,
                           weaving=True, weave_origin=origin)

    def test_gloves_wave_toward_destination_and_down_in_both_directions(self):
        right = weave_view_pose(self.status("left"))
        left = weave_view_pose(self.status("right"))
        self.assertTrue(0 < right.hand_x <= 14)
        self.assertTrue(-14 <= left.hand_x < 0)
        self.assertTrue(0 < right.hand_y <= 12)
        self.assertEqual(right.hand_y, left.hand_y)
        self.assertTrue(right.world_y < 0 and left.world_y < 0)
        self.assertTrue(0 < right.roll <= 3.5 and -3.5 <= left.roll < 0)

    def test_wave_returns_up_at_either_end_of_the_path(self):
        for origin, sign in (("left", 1), ("right", -1)):
            start = weave_view_pose(self.status(origin, sign * .26))
            middle = weave_view_pose(self.status(origin, 0))
            end = weave_view_pose(self.status(origin, -sign * .26))
            self.assertAlmostEqual(start.hand_y, 0)
            self.assertGreater(middle.hand_y, start.hand_y)
            self.assertAlmostEqual(end.hand_y, 0)

    def test_untracked_or_inactive_pose_has_no_wave(self):
        for status in (replace(self.status(), tracked=False), replace(self.status(), calibration=0),
                       replace(self.status(), weaving=False), replace(self.status(), weave_origin=None)):
            self.assertEqual(weave_view_pose(status), WeaveViewPose())

    def test_smooth_visual_return_does_not_keep_defense_active(self):
        animation = BoxingAnimation()
        active = self.status()
        first = animation.view_pose(active, 10)
        self.assertEqual(animation.view_pose(active, 10), first)
        animation.view_pose(active, 10.1)
        recovered = replace(active, weaving=False, active=False, vertical=0)
        residual = animation.view_pose(recovered, 10.15)
        self.assertGreater(residual.hand_y, 0)
        self.assertFalse(defense_sample(GuardStatus(10.15, True), recovered).evading)
        for i in range(1, 15):
            pose = animation.view_pose(recovered, 10.15 + i * .05)
        self.assertLess(abs(pose.hand_y), .01)


if __name__ == "__main__":
    unittest.main()
