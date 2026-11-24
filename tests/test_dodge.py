"""회피의 느슨한 기준, 중복 방지, 복귀, 추적 단절, 연습 타이밍을 검사한다."""

from dataclasses import replace
from types import SimpleNamespace as Item
import unittest
from unittest.mock import MagicMock, patch

from dodge_detector import DodgeDetector, DodgeEvent, HeadObservation, head_observation
from dodge_practice import DodgePractice
from sandbag_session import KeyboardInput


class DodgeTests(unittest.TestCase):
    def setUp(self):
        self.detector = DodgeDetector()
        self.now = 0.0
        self.events = []
        self.feed(0, 20)
        self.assertEqual(self.detector.state, "READY")

    def feed(self, offset, frames=1, **overrides):
        for _ in range(frames):
            self.now += .05
            observation = None if offset is None else replace(HeadObservation(320 + offset * 200, 200), **overrides)
            self.events.extend(self.detector.update(self.now, observation))

    def test_small_left_motion_is_counted_before_half_a_shoulder_width(self):
        self.feed(.19, 6)
        self.assertEqual(self.detector.counts, {"left": 1, "right": 0})
        self.assertEqual(self.events[0].side, "left")

    def test_small_right_motion_is_counted(self):
        self.feed(-.19, 6)
        self.assertEqual(self.detector.counts, {"left": 0, "right": 1})

    def test_neutral_jitter_is_not_a_dodge(self):
        for _ in range(20):
            self.feed(.07)
            self.feed(-.07)
        self.assertEqual(self.events, [])

    def test_holding_one_side_counts_only_once(self):
        self.feed(.3, 60)
        self.assertEqual(len(self.events), 1)

    def test_directly_crossing_to_other_side_does_not_rearm(self):
        self.feed(.3, 8)
        self.feed(-.3, 12)
        self.assertEqual(len(self.events), 1)
        self.feed(0, 8)
        self.feed(-.3, 8)
        self.assertEqual([e.side for e in self.events], ["left", "right"])

    def test_single_frame_spike_does_not_count(self):
        self.feed(.24)
        self.feed(0, 6)
        self.assertEqual(self.events, [])

    def test_missing_input_does_not_complete_a_dodge_or_bridge_tracking_gap(self):
        self.feed(.3, 8)
        self.feed(None, 10)
        self.feed(-.3, 8)
        self.assertEqual(len(self.events), 1)
        self.feed(0, 8)
        self.feed(-.3, 8)
        self.assertEqual(len(self.events), 2)

    def test_a_long_frame_gap_requires_center_before_new_dodge(self):
        self.now += 1
        self.feed(.3, 8)
        self.assertEqual(self.events, [])
        self.feed(0, 8)
        self.feed(.3, 8)
        self.assertEqual(len(self.events), 1)

    def test_current_shoulder_scale_change_does_not_create_motion(self):
        self.feed(0, 8, shoulder_width=100)
        self.assertEqual(self.events, [])

    def test_duplicate_timestamp_does_not_recount(self):
        self.feed(.3, 6)
        self.assertEqual(self.detector.update(self.now, HeadObservation(380, 200)), ())
        self.assertEqual(len(self.events), 1)

    def test_unstable_start_does_not_calibrate(self):
        detector = DodgeDetector()
        for index in range(30):
            detector.update(index * .05, HeadObservation(320 + (index % 2) * 60, 200))
        self.assertIsNone(detector.baseline)

    def test_anatomical_direction_works_when_source_x_axis_is_reversed(self):
        detector = DodgeDetector()
        for index in range(20):
            detector.update(index * .05, HeadObservation(320, 200, -1))
        events = []
        for index in range(8):
            events.extend(detector.update(1 + index * .05, HeadObservation(280, 200, -1)))
        self.assertEqual([e.side for e in events], ["left"])


class HeadFeatureTests(unittest.TestCase):
    def pose(self):
        pose = [Item(x=.5, y=.3, z=0, visibility=.99, presence=.99) for _ in range(33)]
        pose[11].x, pose[12].x = .7, .3
        pose[11].y = pose[12].y = .5
        pose[7].x, pose[8].x = .45, .55
        return pose

    def test_ears_reduce_nose_turn_influence(self):
        pose = self.pose()
        pose[0].x = .6
        self.assertAlmostEqual(head_observation(pose, 640, 480).x, 320)

    def test_missing_head_or_shoulders_are_not_motion(self):
        self.assertIsNone(head_observation([], 640, 480))
        pose = self.pose()
        pose[0].visibility = .1
        self.assertIsNone(head_observation(pose, 640, 480))

    def test_hidden_ears_fall_back_to_visible_nose(self):
        pose = self.pose()
        pose[7].visibility = .1
        pose[0].x = .52
        self.assertAlmostEqual(head_observation(pose, 640, 480).x, .52 * 640)


class PracticeTests(unittest.TestCase):
    def cue(self):
        practice = DodgePractice()
        practice.update(0, True, True)
        practice.update(3, True, True)
        self.assertEqual(practice.phase, "CUE")
        return practice

    def test_correct_dodge_in_generous_window_succeeds_once(self):
        practice = self.cue()
        event = DodgeEvent("left", 4.8, 1)
        self.assertTrue(practice.accept(event))
        self.assertFalse(practice.accept(event))
        self.assertEqual((practice.successes, practice.misses), (1, 0))

    def test_wrong_direction_is_a_miss(self):
        practice = self.cue()
        self.assertFalse(practice.accept(DodgeEvent("right", 4, 1)))
        self.assertEqual((practice.successes, practice.misses), (0, 1))

    def test_early_or_late_dodge_is_not_success(self):
        practice = self.cue()
        self.assertFalse(practice.accept(DodgeEvent("left", 2.9, 1)))
        self.assertFalse(practice.accept(DodgeEvent("left", 5.1, 2)))
        practice.update(5.2, True, True)
        self.assertEqual(practice.misses, 1)

    def test_lost_tracking_cancels_cue_without_penalty(self):
        practice = self.cue()
        practice.update(4, False, False)
        practice.update(9, True, True)
        self.assertEqual((practice.phase, practice.misses), ("WAIT", 0))

    def test_next_cue_alternates_after_centered_recovery(self):
        practice = self.cue()
        practice.accept(DodgeEvent("left", 4, 1))
        practice.update(5, True, False)
        practice.update(6, True, False)
        self.assertIsNone(practice.deadline)
        practice.update(7, True, True)
        practice.update(10, True, True)
        self.assertEqual((practice.phase, practice.side), ("CUE", "right"))

    def test_keyboard_uses_same_detector_and_requires_release(self):
        keyboard = KeyboardInput(10)
        events = []
        for index in range(1, 31):
            events.extend(keyboard.update_dodge(10 + index * .02, .02, {"left": True}))
        self.assertEqual(len(events), 1)
        for index in range(31, 61):
            events.extend(keyboard.update_dodge(10 + index * .02, .02, {}))
        for index in range(61, 91):
            events.extend(keyboard.update_dodge(10 + index * .02, .02, {"right": True}))
        self.assertEqual([e.side for e in events], ["left", "right"])


class WorkerDodgeTests(unittest.TestCase):
    def test_head_reset_and_dodge_event_reach_game_queue_in_order(self):
        import check_punches as tracking
        worker = tracking.PunchWorker(b"pose", b"hand", Item(camera=0, backend="auto", fist_threshold=.5, diagnostics=False), publish_events=True)
        worker.dodge_reset_event.set()
        detector = MagicMock()
        event = DodgeEvent("left", 1, 1)
        detector.update.return_value = (event,)
        detector.snapshot.return_value = DodgeDetector().snapshot()
        camera = MagicMock()
        frame = tracking.np.zeros((12, 16, 3), dtype="uint8")

        def recognize(image, timestamp):
            worker.stop_event.set()
            return Item(hand_landmarks=[], gestures=[])

        with patch.object(tracking.base, "create_landmarker") as pose, patch.object(tracking, "create_gesture_recognizer") as hand:
            pose.return_value.__enter__.return_value.detect_for_video.return_value = Item(pose_landmarks=[], pose_world_landmarks=[])
            hand.return_value.__enter__.return_value.recognize_for_video.side_effect = recognize
            with patch.object(tracking.base, "open_camera", return_value=(camera, frame)), patch.object(tracking, "DodgeDetector", return_value=detector):
                worker.run()
        self.assertEqual(worker.event_queue.get_nowait(), ("dodge_reset", None))
        self.assertEqual(worker.event_queue.get_nowait(), ("dodge", event))
        self.assertEqual(worker.snapshot()[0].dodge, detector.snapshot.return_value)
        camera.release.assert_called_once()


if __name__ == "__main__":
    unittest.main()
