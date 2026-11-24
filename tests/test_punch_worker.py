"""새 추론 루프의 오류 처리와 카메라 해제를 검증한다. 실제 카메라는 열지 않는다."""

from types import SimpleNamespace as Item
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

import check_punches as experiment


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


if __name__ == "__main__":
    unittest.main()
