"""새 추론 루프의 오류 처리와 카메라 해제를 검증한다. 실제 카메라는 열지 않는다."""

from types import SimpleNamespace as Item
import unittest
import queue
from unittest.mock import MagicMock, patch

import numpy as np

import check_punches as experiment
from punch_detector import PunchEvent


class WorkerTests(unittest.TestCase):
    def worker(self):
        args = Item(camera=0, backend="auto", fist_threshold=.5, diagnostics=False)
        return experiment.PunchWorker(b"pose", b"hand", args)

    def test_cancelled_start_skips_models_and_camera(self):
        worker = self.worker()
        worker.stop_event.set()
        with patch.object(experiment.base, "create_landmarker") as pose:
            with patch.object(experiment.base, "open_camera") as camera:
                worker.run()
        pose.assert_not_called()
        camera.assert_not_called()

    def test_gesture_failure_releases_camera_and_both_models(self):
        worker = self.worker()
        camera = MagicMock()
        frame = np.zeros((12, 16, 3), dtype=np.uint8)
        with patch.object(experiment.base, "create_landmarker") as pose:
            with patch.object(experiment, "create_gesture_recognizer") as hand:
                hand.return_value.__enter__.return_value.recognize_for_video.side_effect = RuntimeError("TEST_GESTURE_FAILURE")
                with patch.object(experiment.base, "open_camera", return_value=(camera, frame)):
                    worker.run()
        self.assertEqual(worker.error, "TEST_GESTURE_FAILURE")
        camera.release.assert_called_once()
        pose.return_value.__exit__.assert_called_once()
        hand.return_value.__exit__.assert_called_once()

    def test_empty_frame_results_publish_without_false_punches(self):
        worker = self.worker()
        camera = MagicMock()
        camera.getBackendName.return_value = "TEST"
        frame = np.zeros((12, 16, 3), dtype=np.uint8)

        def detect(image, timestamp):
            worker.stop_event.set()
            return Item(hand_landmarks=[], gestures=[])

        with patch.object(experiment.base, "create_landmarker") as pose:
            pose.return_value.__enter__.return_value.detect_for_video.return_value = Item(pose_landmarks=[], pose_world_landmarks=[])
            with patch.object(experiment, "create_gesture_recognizer") as hand:
                hand.return_value.__enter__.return_value.recognize_for_video.side_effect = detect
                with patch.object(experiment.base, "open_camera", return_value=(camera, frame)):
                    worker.run()
        latest, error = worker.snapshot()
        self.assertEqual(error, "")
        self.assertEqual(latest.sequence, 1)
        self.assertTrue(all(status.completed == 0 for status in latest.arms.values()))
        camera.release.assert_called_once()

    def test_reference_queue_preserves_the_original_button_time(self):
        worker = self.worker()
        worker.reference_requests.put(("right", 123.0))
        arm = MagicMock()
        arm.prepare_extension_reference.return_value = True
        detector = MagicMock()
        detector.arms = {"right": arm}
        detector.update.return_value = ()
        detector.snapshot.return_value = {}
        worker.detector = detector
        camera = MagicMock()
        frame = np.zeros((12, 16, 3), dtype=np.uint8)

        def detect(image, timestamp):
            worker.stop_event.set()
            return Item(hand_landmarks=[], gestures=[])

        with patch.object(experiment.base, "create_landmarker") as pose, patch.object(experiment, "create_gesture_recognizer") as hand:
            pose.return_value.__enter__.return_value.detect_for_video.return_value = Item(pose_landmarks=[], pose_world_landmarks=[])
            hand.return_value.__enter__.return_value.recognize_for_video.side_effect = detect
            with patch.object(experiment.base, "open_camera", return_value=(camera, frame)):
                worker.run()
        arm.prepare_extension_reference.assert_called_once_with(123.0)
        self.assertEqual(worker.error, "")

    def test_event_queue_keeps_punches_when_ui_only_reads_latest_frame(self):
        worker = self.worker()
        worker.publish_events = True
        camera = MagicMock()
        frame = np.zeros((12, 16, 3), dtype=np.uint8)
        camera.read.return_value = (True, frame)
        detector = MagicMock()
        first = PunchEvent("right", "extended", 1, 1)
        second = PunchEvent("right", "returned", 2, 1)

        def update(now, observations, *, suppress_attack=False):
            if worker.frames == 1:
                worker.stop_event.set()
                return (second,)
            return (first,)

        detector.update.side_effect = update
        detector.snapshot.return_value = {}
        worker.detector = detector
        worker.reset_event.set()
        with patch.object(experiment.base, "create_landmarker") as pose, patch.object(experiment, "BilateralPunchDetector", return_value=detector):
            pose.return_value.__enter__.return_value.detect_for_video.return_value = Item(pose_landmarks=[], pose_world_landmarks=[])
            with patch.object(experiment, "create_gesture_recognizer") as hand:
                hand.return_value.__enter__.return_value.recognize_for_video.return_value = Item(hand_landmarks=[], gestures=[])
                with patch.object(experiment.base, "open_camera", return_value=(camera, frame)):
                    worker.run()
        self.assertEqual(worker.snapshot()[0].sequence, 2)
        messages = []
        while True:
            try:
                messages.append(worker.event_queue.get_nowait())
            except queue.Empty:
                break
        self.assertEqual(messages[0], ("reset", None))
        self.assertEqual([kind for kind, _ in messages], ["reset", "defense", "punch", "defense", "punch"])
        punches = [delivery for kind, delivery in messages if kind == "punch"]
        self.assertEqual([delivery.event for delivery in punches], [first, second])
        self.assertTrue(all(delivery.recognized_at >= delivery.event.timestamp for delivery in punches))
        samples = [sample for kind, sample in messages if kind == "defense"]
        self.assertEqual(len(samples), 2)
        self.assertLess(samples[0].timestamp, samples[1].timestamp)
        self.assertEqual(samples[-1], worker.snapshot()[0].defense)


class OverlayHistoryTests(unittest.TestCase):
    def test_missing_hand_follows_visible_wrist_and_expires_from_last_detection(self):
        def point(x, visibility=1.0):
            return Item(x=x, y=.5, visibility=visibility, presence=1.0)

        history = experiment.OverlayHistory()
        pose = [point(.5) for _ in range(33)]
        pose[13], pose[15], pose[16] = point(.6), point(.7), point(.3)
        left = Item(landmarks=(point(.72),))
        right = Item(landmarks=(point(.32),))
        history.update(1.0, pose, {"left": left, "right": right})

        pose[13], pose[15] = point(.9, visibility=.1), point(.8)
        bridge = history.update(1.06, pose, {"right": right})
        self.assertEqual(bridge.joints, {13: (1.0, (.6, .5))})
        self.assertEqual(set(bridge.hands), {"left"})
        seen_at, points = bridge.hands["left"]
        self.assertEqual(seen_at, 1.0)
        self.assertAlmostEqual(points[0][0], .82)

        clear = history.update(1.19, pose, {"left": left})
        self.assertEqual(clear.joints, {})
        self.assertEqual(set(clear.hands), {"right"})
        gone = history.update(1.38, (), {})
        self.assertEqual(gone.joints, {})
        self.assertEqual(gone.hands, {})

    def test_render_expires_held_points_even_when_no_new_camera_frame_arrives(self):
        held = experiment.HeldOverlay({13: (1.0, (.6, .5))}, {"left": (1.0, ((.72, .5),))})
        frame = Item(pose=(), hands={}, held_overlay=held)
        with patch.object(experiment.time, "perf_counter", side_effect=[1.10, 1.19]):
            with patch.object(experiment.base, "draw_skeleton") as skeleton, patch.object(experiment, "draw_hand") as hand:
                experiment.draw_tracking_overlay(None, frame, None, True)
                skeleton.assert_called_once_with(None, (), None, True, held={13: (.6, .5)})
                hand.assert_called_once_with(None, ((.72, .5),), None, True, experiment.base.MUTED)
                skeleton.reset_mock()
                hand.reset_mock()
                experiment.draw_tracking_overlay(None, frame, None, True)
                skeleton.assert_called_once_with(None, (), None, True, held={})
                hand.assert_not_called()


if __name__ == "__main__":
    unittest.main()
