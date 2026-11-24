"""더킹·위빙 경로, 중복 방지, 복귀, 추적 단절과 연습 규칙 검사."""

from dataclasses import replace
from types import SimpleNamespace as Item
import unittest
from unittest.mock import MagicMock, patch

from dodge_detector import DodgeDetector, DodgeEvent, HeadObservation, head_observation
from dodge_practice import DodgePractice
from sandbag_session import KeyboardInput


class DodgeTests(unittest.TestCase):
    def setUp(self):
        self.detector, self.now, self.events = DodgeDetector(), 0.0, []
        self.feed(0, 0, 20)
        self.assertEqual(self.detector.state, "READY")

    def feed(self, x, y=0, frames=1, **overrides):
        for _ in range(frames):
            self.now += .05
            observation = None if x is None else replace(HeadObservation(320 + x * 200, 200, y=200 + y * 200), **overrides)
            self.events.extend(self.detector.update(self.now, observation))

    def duck(self, sign=1):
        self.feed(sign * .22, .22, 6)
        self.feed(0, 0, 9)

    def weave(self, origin=1):
        self.feed(.28 * origin, 0, 6)
        self.feed(.28 * origin, .24, 5)
        self.feed(0, .27, 4)
        self.feed(-.28 * origin, .24, 4)
        self.feed(-.28 * origin, 0, 9)

    def test_small_diagonal_duck_counts_after_rising(self):
        self.feed(.19, .18, 6)
        self.assertEqual(self.events, [])
        self.assertTrue(self.detector.snapshot().active)
        self.feed(0, 0, 9)
        self.assertEqual([(e.kind, e.side) for e in self.events], [("duck", "left")])

    def test_right_duck(self):
        self.duck(-1)
        self.assertEqual(self.detector.motions["duck_right"], 1)

    def test_horizontal_slide_does_not_count_as_duck_or_weave(self):
        self.feed(.3, 0, 8)
        self.feed(-.3, 0, 8)
        self.feed(0, 0, 8)
        self.assertEqual(self.events, [])

    def test_vertical_dip_without_side_direction_is_not_a_side_duck(self):
        self.feed(0, .25, 6)
        self.feed(0, 0, 8)
        self.assertEqual(self.events, [])

    def test_noise_and_shallow_movement_do_not_count(self):
        self.feed(.25, .08, 10)
        self.feed(-.25, .08, 10)
        self.feed(0, 0, 8)
        self.assertEqual(self.events, [])

    def test_holding_low_does_not_count_and_rise_counts_once(self):
        self.feed(.25, .25, 25)
        self.assertEqual(self.events, [])
        self.feed(0, 0, 30)
        self.assertEqual(len(self.events), 1)

    def test_left_to_right_weave_is_not_also_a_duck(self):
        self.weave(1)
        self.assertEqual([(e.kind, e.start_side, e.side) for e in self.events], [("weave", "left", "right")])
        self.assertEqual(self.detector.motions["duck_left"] + self.detector.motions["duck_right"], 0)

    def test_right_to_left_weave(self):
        self.weave(-1)
        self.assertEqual(self.detector.motions["weave_right_to_left"], 1)

    def test_weaving_can_chain_from_endpoint_without_center_hold(self):
        self.weave(1)
        self.feed(-.28, .24, 5)
        self.feed(0, .27, 4)
        self.feed(.28, .24, 4)
        self.feed(.28, 0, 9)
        self.assertEqual([e.kind for e in self.events], ["weave", "weave"])
        self.assertEqual([e.side for e in self.events], ["right", "left"])

    def test_no_duck_is_emitted_before_weave_classification(self):
        self.feed(.28, 0, 6)
        self.feed(.28, .24, 5)
        self.feed(-.28, .24, 7)
        self.assertEqual(self.events, [])
        self.feed(-.28, 0, 9)
        self.assertEqual([e.kind for e in self.events], ["weave"])

    def test_crossing_only_after_rise_does_not_relabel_completed_duck_as_weave(self):
        self.feed(.28, 0, 6)
        self.feed(.28, .24, 6)
        self.feed(.28, 0, 9)
        self.feed(-.28, 0, 9)
        self.assertEqual([e.kind for e in self.events], ["duck"])

    def test_lost_tracking_cannot_complete_a_motion(self):
        self.feed(.28, .24, 5)
        self.feed(None, frames=10)
        self.feed(-.28, 0, 8)
        self.assertEqual(self.events, [])
        self.feed(0, 0, 10)
        self.duck(-1)
        self.assertEqual([e.kind for e in self.events], ["duck"])

    def test_long_frame_gap_requires_center_before_new_motion(self):
        self.now += 1
        self.duck()
        self.assertEqual(self.events, [])
        self.duck()
        self.assertEqual(len(self.events), 1)

    def test_single_frame_large_spike_is_not_a_completed_duck(self):
        self.feed(.4, .7)
        self.feed(0, 0, 12)
        self.assertEqual(self.events, [])

    def test_motion_timeout_cancels_without_completion(self):
        self.feed(.25, .25, 75)
        self.feed(0, 0, 12)
        self.assertEqual(self.events, [])

    def test_shoulder_width_change_alone_does_not_create_motion(self):
        self.feed(0, 0, 12, shoulder_width=100)
        self.assertEqual(self.events, [])

    def test_duplicate_timestamp_does_not_recount(self):
        self.duck()
        self.assertEqual(self.detector.update(self.now, HeadObservation(320, 200, y=200)), ())
        self.assertEqual(len(self.events), 1)

    def test_vertical_movement_during_calibration_does_not_set_neutral(self):
        detector = DodgeDetector()
        for index in range(30):
            detector.update(index * .05, HeadObservation(320, 200, y=200 + (index % 2) * 60))
        self.assertIsNone(detector.baseline)

    def test_direction_uses_anatomical_axis(self):
        detector = DodgeDetector()
        for index in range(20):
            detector.update(index * .05, HeadObservation(320, 200, -1, 200))
        events = []
        for index in range(1, 8):
            events.extend(detector.update(1 + index * .05, HeadObservation(275, 200, -1, 245)))
        for index in range(8, 18):
            events.extend(detector.update(1 + index * .05, HeadObservation(320, 200, -1, 200)))
        self.assertEqual([(e.kind, e.side) for e in events], [("duck", "left")])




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
        self.assertFalse(practice.accept(DodgeEvent("left", 6.1, 2)))
        practice.update(6.2, True, True)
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
        self.assertEqual(len(events), 0)
        for index in range(31, 61):
            events.extend(keyboard.update_dodge(10 + index * .02, .02, {}))
        for index in range(61, 91):
            events.extend(keyboard.update_dodge(10 + index * .02, .02, {"right": True}))
        for index in range(91, 121):
            events.extend(keyboard.update_dodge(10 + index * .02, .02, {}))
        self.assertEqual([e.side for e in events], ["left", "right"])

    def test_wrong_motion_kind_cannot_satisfy_matching_direction(self):
        practice = self.cue()
        practice.accept(DodgeEvent("left", 4, 1, "weave", "right"))
        self.assertEqual((practice.successes, practice.misses), (0, 1))

    def test_sequence_contains_both_ducks_and_both_weaving_directions(self):
        self.assertEqual(DodgePractice.sequence, (("duck", "left"), ("duck", "right"), ("weave", "right"), ("weave", "left")))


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
