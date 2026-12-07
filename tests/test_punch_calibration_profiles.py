from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from punch_calibration import CurveCalibration, load_profiles, save_profiles
from punch_detector import ArmObservation, PunchConfig
from punch_motion import PunchMotion


class CurveProfileTests(unittest.TestCase):
    def setUp(self):
        self.guard = ArmObservation(92, .70, .3, .20, .95, hand_extent=.3,
                                    wrist_x=-.45, wrist_y=-.45)
        self.config = PunchConfig()
        self.arm = SimpleNamespace(state="READY", baseline=self.guard, config=self.config)

    def teach(self, kind, path):
        calibration = CurveCalibration()
        for repetition in range(3):
            start = repetition * 8
            calibration.start(start, "right", kind, self.arm)
            for number, observation in enumerate((self.guard, *path, self.guard)):
                result = calibration.update(start + 1.05 + .10 * number, {"right": observation})
            if repetition < 2:
                self.assertIsNone(result)
        return result

    def test_three_labeled_hooks_can_teach_an_angle_outside_the_default_range(self):
        endpoint = replace(self.guard, angle=156, wrist_x=.05)
        key, profile = self.teach("hook", (endpoint,))
        self.assertEqual(key, ("right", "hook"))
        self.assertLessEqual(profile.angle_min, 156)
        self.assertGreaterEqual(profile.angle_max, 156)
        motion = PunchMotion("right", self.config)
        motion.observe(1.0, self.guard)
        motion.observe(1.1, endpoint)
        self.assertIsNone(motion.decide(1.1, endpoint, self.guard, True).kind)
        motion.profiles["hook"] = profile
        self.assertEqual(motion.decide(1.1, endpoint, self.guard, True).kind, "hook")
        self.assertIsNone(motion.decide(1.1, replace(endpoint, angle=85), self.guard, True).kind)

    def test_uppercut_profile_persists_and_keeps_its_direction(self):
        low = replace(self.guard, angle=85, wrist_y=-.31)
        endpoint = replace(self.guard, angle=97, wrist_x=.05, wrist_y=-.56)
        key, profile = self.teach("uppercut", (low, endpoint))
        with TemporaryDirectory() as directory:
            path = Path(directory) / "punch_profile.json"
            save_profiles(path, {key: profile})
            self.assertEqual(load_profiles(path), {("right", "uppercut"): profile})
            path.write_text("invalid json", encoding="utf-8")
            self.assertEqual(load_profiles(path), {})
        motion = PunchMotion("right", self.config)
        motion.profiles["uppercut"] = profile
        for timestamp, observation in ((1.0, self.guard), (1.1, low), (1.2, endpoint)):
            motion.observe(timestamp, observation)
        self.assertEqual(motion.decide(1.2, endpoint, self.guard, True).kind, "uppercut")

    def test_static_pose_or_a_missing_return_cannot_complete_calibration(self):
        calibration = CurveCalibration()
        calibration.start(0, "right", "hook", self.arm)
        endpoint = replace(self.guard, wrist_x=.06)
        calibration.update(1.1, {"right": self.guard})
        calibration.update(1.3, {"right": endpoint})
        calibration.update(1.5, {"right": endpoint})
        self.assertIsNone(calibration.update(7.1, {"right": None}))
        self.assertFalse(calibration.samples)
        calibration.start(8, "right", "hook", self.arm)
        calibration.update(9.1, {"right": self.guard})
        calibration.update(9.3, {"right": self.guard})
        self.assertIsNone(calibration.update(15.1, {"right": self.guard}))
        self.assertFalse(calibration.samples)

    def test_hook_sample_can_return_to_a_slightly_different_guard(self):
        calibration = CurveCalibration()
        calibration.start(0, "right", "hook", self.arm)
        endpoint = replace(self.guard, angle=105, wrist_x=.02)
        returned_guard = replace(self.guard, wrist_y=-.24)
        for now, observation in ((1.05, self.guard), (1.2, endpoint), (1.45, returned_guard)):
            calibration.update(now, {"right": observation})
        self.assertEqual(len(calibration.samples["right", "hook"]), 1)
