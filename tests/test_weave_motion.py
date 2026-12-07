"""1인칭 점검 시점도 웹캠 좌표 대신 고정 회피 애니메이션을 사용한다."""

from dataclasses import replace
import unittest

from boxing_scene import BoxingAnimation, WeaveViewPose
from dodge_detector import DodgeStatus
from defense_practice import defense_sample
from guard_detector import GuardStatus


class WeaveMotionTests(unittest.TestCase):
    def status(self, origin="left", offset=0):
        return DodgeStatus("CENTER", offset, 1, {}, True, .22, True,
                           weaving=True, weave_origin=origin)

    def test_camera_coordinates_do_not_change_view_motion(self):
        near, far = BoxingAnimation(), BoxingAnimation()
        for frame in range(80):
            now = 10 + frame / 60
            self.assertEqual(near.view_pose(self.status(offset=.05), now),
                             far.view_pose(replace(self.status(offset=.9), vertical=.7), now))

    def test_both_weave_directions_mirror_the_same_motion(self):
        right, left = BoxingAnimation(), BoxingAnimation()
        for frame in range(60):
            now = 10 + frame / 60
            a = right.view_pose(self.status("left"), now)
            b = left.view_pose(self.status("right"), now)
            self.assertAlmostEqual(a.hand_x, -b.hand_x)
            self.assertAlmostEqual(a.hand_y, b.hand_y)
            self.assertAlmostEqual(a.roll, -b.roll)

    def test_untracked_or_uncalibrated_status_does_not_start_motion(self):
        for status in (replace(self.status(), tracked=False), replace(self.status(), calibration=0),
                       replace(self.status(), weaving=False), replace(self.status(), weave_origin=None)):
            self.assertEqual(BoxingAnimation().view_pose(status, 10), WeaveViewPose())

    def test_preset_finishes_after_input_ends_without_extending_defense(self):
        animation = BoxingAnimation()
        active = self.status()
        animation.view_pose(active, 10)
        animation.view_pose(active, 10.1)
        recovered = replace(active, weaving=False, active=False, vertical=0)
        residual = animation.view_pose(recovered, 10.2)
        self.assertGreater(residual.hand_y, 0)
        self.assertFalse(defense_sample(GuardStatus(10.15, True), recovered).evading)
        for i in range(1, 150):
            pose = animation.view_pose(recovered, 10.2 + i / 60)
        self.assertLess(abs(pose.hand_y), .01)


if __name__ == "__main__":
    unittest.main()
