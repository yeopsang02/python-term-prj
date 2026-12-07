"""주먹 클립은 인식 비율·프레임 수와 독립적으로 한 번 재생한다."""

from types import SimpleNamespace as Status
import unittest

from punch_animation import PUNCH_TIMINGS, PresetPunch


class PunchAnimationTests(unittest.TestCase):
    def test_all_six_punches_load_strike_and_return_once_without_holding(self):
        for side in ("left", "right"):
            for kind in ("straight", "hook", "uppercut"):
                with self.subTest(side=side, kind=kind):
                    clip = PresetPunch(side)
                    held = Status(state="EXTENDED", kind=kind, progress=1)
                    self.assertEqual(clip.update(10, held).extension, 0)
                    timing = clip.timing
                    contact = 10 + timing.load + timing.strike
                    self.assertGreater(clip.update(10 + timing.load, held).preparation, 0)
                    self.assertAlmostEqual(clip.update(contact, held).extension, 1)
                    returning = clip.update(contact + timing.contact + timing.recovery / 2, held)
                    self.assertTrue(returning.recovering)
                    self.assertAlmostEqual(returning.extension, .5)
                    for age in (timing.duration + .01, 1., 2.):
                        self.assertFalse(clip.update(10 + age, held).active)

    def test_raw_progress_and_early_return_do_not_warp_the_clip(self):
        first, second = PresetPunch("right"), PresetPunch("right")
        for clip in (first, second):
            clip.update(10, Status(state="EXTENDED", progress=.2, kind="hook"))
        for frame in range(1, 40):
            now = 10 + frame / 60
            self.assertEqual(first.update(now, Status(state="EXTENDED", progress=.95, kind="hook")),
                             second.update(now, Status(state="RETURNING", progress=.05, kind="hook")))

    def test_sampling_at_30_and_120_fps_agrees_and_calibration_does_not_fire(self):
        for state in ("READY", "EXTENDING", "CAPTURING_EXTENSION", "CALIBRATING", "UNTRACKED"):
            self.assertFalse(PresetPunch("left").update(10, Status(state=state, kind="straight")).active)
        first, second = PresetPunch("left"), PresetPunch("left")
        held = Status(state="EXTENDED", kind="uppercut")
        first.update(10, held)
        second.update(10, held)
        for frame in range(1, 61):
            a = first.update(10 + frame / 30, held)
            for subframe in range(4):
                b = second.update(10 + (frame - 1) / 30 + (subframe + 1) / 120, held)
            self.assertAlmostEqual(a.extension, b.extension)
            self.assertAlmostEqual(a.preparation, b.preparation)

    def test_next_punch_rearms_and_blends_from_current_extension(self):
        clip = PresetPunch("left")
        clip.confirm(10, "hook")
        clip.update(10.23, Status(state="READY", kind="hook"))
        before = clip.sample(10.24)
        clip.confirm(10.24, "hook")
        self.assertEqual(before.extension, clip.sample(10.24).extension)
        self.assertEqual(before.preparation, clip.sample(10.24).preparation)

    def test_new_confirmed_hit_plays_even_if_camera_skipped_neutral_frame(self):
        clip = PresetPunch("left")
        clip.confirm(10, "straight")
        clip.update(10.1, Status(state="EXTENDED", kind="straight"))
        contact = clip.confirm(10.3, "hook")
        self.assertEqual(clip.kind, "hook")
        self.assertGreater(contact, 10.3)
        self.assertAlmostEqual(clip.sample(contact).extension, 1)

    def test_state_and_hit_notification_share_one_clip(self):
        clip = PresetPunch("right")
        clip.update(10, Status(state="EXTENDED", kind="uppercut"))
        expected = clip.sample(10.04)
        clip.confirm(10.04, "uppercut")
        self.assertEqual(clip.sample(10.04), expected)

    def test_each_phase_joins_without_position_or_velocity_jump(self):
        for timing in PUNCH_TIMINGS.values():
            clip = PresetPunch("right")
            clip.start(10, next(name for name, value in PUNCH_TIMINGS.items() if value == timing))
            for age in (timing.load, timing.load + timing.strike,
                        timing.load + timing.strike + timing.contact, timing.duration):
                at = 10 + age
                before, center, after = (clip.sample(at + d) for d in (-1e-5, 0, 1e-5))
                for field in ("extension", "preparation"):
                    self.assertLess(abs(getattr(before, field) - getattr(center, field)), 1e-6)
                    self.assertLess(abs(getattr(after, field) - getattr(center, field)), 1e-6)


if __name__ == "__main__":
    unittest.main()
