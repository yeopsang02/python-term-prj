"""머리 위치에 따른 더킹 구간과 중복 방지·추적 누락을 검사한다."""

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
        self.feed(0, frames=20)
        self.assertEqual(self.detector.state, "CENTER")

    def feed(self, x, y=0, frames=1, **overrides):
        for _ in range(frames):
            self.now += .05
            observation = None if x is None else replace(
                HeadObservation(320 + x * 200, 200, y=200 + y * 200, frame_height=480), **overrides)
            self.events.extend(self.detector.update(self.now, observation))

    def test_widened_center_accepts_nineteen_percent_motion(self):
        self.feed(.19, frames=8)
        self.assertEqual(self.detector.state, "CENTER")
        self.assertFalse(self.detector.snapshot().active)
        self.assertEqual(self.events, [])

    def test_left_edge_requires_lowering_even_below_the_top_third(self):
        self.feed(.32, frames=8)
        self.assertFalse(self.detector.snapshot().active)
        self.assertEqual(self.events, [])
        self.feed(.32, .22, 8)
        self.assertTrue(self.detector.snapshot().active)
        self.assertEqual([(e.kind, e.side) for e in self.events], [("duck", "left")])

    def test_right_edge_evades_without_a_u_shaped_path(self):
        self.feed(-.32, .22, 8)
        self.assertTrue(self.detector.snapshot().active)
        self.assertEqual(self.detector.counts, {"left": 0, "right": 1})

    def test_center_vertical_dip_is_not_position_evasion(self):
        self.feed(0, .6, 8)
        self.assertFalse(self.detector.snapshot().active)

    def test_attack_lock_covers_dodge_preparation_and_one_missing_head_frame(self):
        self.feed(.16, .10)
        self.assertFalse(self.detector.snapshot().active)
        self.assertTrue(self.detector.snapshot().attack_blocked)
        self.feed(None)
        self.assertTrue(self.detector.snapshot().attack_blocked)
        self.feed(None, frames=4)
        self.assertFalse(self.detector.snapshot().attack_blocked)
        self.feed(.33, .22, frames=8)
        self.assertTrue(self.detector.snapshot().active and self.detector.snapshot().attack_blocked)
        self.feed(.33, 0)
        self.assertFalse(self.detector.snapshot().attack_blocked)

    def test_rising_out_of_the_lower_zone_ends_the_duck_immediately(self):
        self.feed(.32, .22, 8)
        self.assertTrue(self.detector.snapshot().active)
        self.feed(.32, .08)
        self.assertFalse(self.detector.snapshot().active)
        self.feed(.32, frames=8)
        self.feed(.32, .22, 8)
        self.assertEqual(len(self.events), 2)

    def test_upper_third_is_excluded_even_when_the_head_drops_from_a_high_guard(self):
        for side in (-1, 1):
            with self.subTest(side=side):
                detector, now = DodgeDetector(), 0.0
                for index in range(20):
                    now = index * .05
                    detector.update(now, HeadObservation(320, 200, y=100, frame_height=480))
                self.assertEqual(detector.snapshot().duck_line_y, 160)
                for y, expected in ((155, False), (164, True)):
                    for _ in range(8):
                        now += .05
                        detector.update(now, HeadObservation(320 + side * 68, 200, y=y, frame_height=480))
                    self.assertEqual(detector.snapshot().active, expected)

    def test_holding_edge_longer_than_three_seconds_still_evades_once(self):
        self.feed(.32, .22, frames=90)
        self.assertTrue(self.detector.snapshot().active)
        self.assertEqual(len(self.events), 1)

    def test_transition_band_is_not_evasion(self):
        self.feed(.24, .22, frames=8)
        self.assertFalse(self.detector.snapshot().active)
        self.assertEqual(self.events, [])

    def test_return_to_expanded_center_rearms_same_side(self):
        self.feed(.32, .22, frames=8)
        self.feed(.19, .22, frames=8)
        self.assertFalse(self.detector.snapshot().active)
        self.feed(.32, .22, frames=8)
        self.assertEqual(len(self.events), 2)

    def test_edge_boundary_jitter_does_not_repeat_entry_count(self):
        self.feed(.32, .22, frames=8)
        self.feed(.23, .22, frames=5)
        self.feed(.32, .22, frames=8)
        self.assertEqual(len(self.events), 1)

    def test_fast_side_to_side_crossing_does_not_require_observed_center_hold(self):
        self.feed(.32, .22, frames=8)
        self.feed(-.32, 0, frames=2)
        self.feed(-.32, .22, frames=8)
        self.assertEqual([e.side for e in self.events], ["left", "right"])

    def test_missing_input_immediately_disables_evasion(self):
        self.feed(.32, .22, frames=8)
        self.feed(None)
        self.assertFalse(self.detector.snapshot().active)
        self.assertFalse(self.detector.snapshot().tracked)

    def test_reacquired_same_edge_restores_position_without_duplicate_count(self):
        self.feed(.32, .22, frames=8)
        self.feed(None, frames=10)
        self.feed(.32, .22, frames=8)
        self.assertTrue(self.detector.snapshot().active)
        self.assertEqual(len(self.events), 1)

    def test_long_frame_gap_needs_fresh_side_confirmation(self):
        self.feed(.32, .22, frames=8)
        self.now += 1
        self.feed(.32, .22)
        self.assertFalse(self.detector.snapshot().active)
        self.feed(.32, .22, frames=3)
        self.assertTrue(self.detector.snapshot().active)
        self.assertEqual(len(self.events), 1)

    def test_single_frame_large_spike_is_not_confirmed(self):
        self.feed(.9, .5)
        self.feed(0, frames=10)
        self.assertEqual(self.events, [])
        self.assertFalse(self.detector.snapshot().active)

    def test_shoulder_width_change_alone_does_not_create_motion(self):
        self.feed(0, frames=12, shoulder_width=100)
        self.assertEqual(self.events, [])

    def test_duplicate_timestamp_does_not_recount(self):
        self.feed(.32, .22, frames=8)
        self.assertEqual(self.detector.update(self.now, HeadObservation(384, 200, y=244)), ())
        self.assertEqual(len(self.events), 1)

    def test_unstable_horizontal_start_does_not_calibrate(self):
        detector = DodgeDetector()
        for index in range(30):
            detector.update(index * .05, HeadObservation(320 + (index % 2) * 60, 200, y=200))
        self.assertIsNone(detector.baseline)

    def test_vertical_start_movement_does_not_block_horizontal_calibration(self):
        detector = DodgeDetector()
        for index in range(30):
            detector.update(index * .05, HeadObservation(320, 200, y=200 + (index % 2) * 60))
        self.assertIsNotNone(detector.baseline)

    def test_direction_uses_anatomical_axis(self):
        detector = DodgeDetector()
        for index in range(20):
            detector.update(index * .05, HeadObservation(320, 200, -1, 200))
        events = []
        for index in range(1, 8):
            events.extend(detector.update(1 + index * .05, HeadObservation(250, 200, -1, 244)))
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
        for index in (0, 7, 8):
            pose[index].visibility = .1
        self.assertIsNone(head_observation(pose, 640, 480))
        pose = self.pose()
        pose[11].visibility = .1
        self.assertIsNone(head_observation(pose, 640, 480))

    def test_visible_ears_keep_head_tracking_when_the_nose_is_hidden_during_weave(self):
        pose = self.pose()
        pose[0].visibility = .1
        observation = head_observation(pose, 640, 480)
        self.assertIsNotNone(observation)
        self.assertAlmostEqual(observation.x, 320)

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
        event = DodgeEvent("left", 4.8, 1, "duck")
        self.assertTrue(practice.accept(event))
        self.assertFalse(practice.accept(event))
        self.assertEqual((practice.successes, practice.misses), (1, 0))

    def test_wrong_direction_is_a_miss(self):
        practice = self.cue()
        self.assertFalse(practice.accept(DodgeEvent("right", 4, 1, "duck")))
        self.assertEqual((practice.successes, practice.misses), (0, 1))

    def test_early_or_late_dodge_is_not_success(self):
        practice = self.cue()
        self.assertFalse(practice.accept(DodgeEvent("left", 2.9, 1, "duck")))
        self.assertFalse(practice.accept(DodgeEvent("left", 6.1, 2, "duck")))
        practice.update(6.2, True, True)
        self.assertEqual(practice.misses, 1)

    def test_lost_tracking_cancels_cue_without_penalty(self):
        practice = self.cue()
        practice.update(4, False, False)
        practice.update(9, True, True)
        self.assertEqual((practice.phase, practice.misses), ("WAIT", 0))

    def test_next_cue_alternates_after_centered_recovery(self):
        practice = self.cue()
        practice.accept(DodgeEvent("left", 4, 1, "duck"))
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
            events.extend(keyboard.update_dodge(10 + index * .02, .02, {"left": True, "down": True}))
        for index in range(61, 91):
            events.extend(keyboard.update_dodge(10 + index * .02, .02, {}))
        for index in range(91, 121):
            events.extend(keyboard.update_dodge(10 + index * .02, .02, {"right": True, "down": True}))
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
