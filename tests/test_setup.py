"""카메라를 켜지 않고 자원 해제와 오류 처리를 확인한다."""

from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

import check_setup as setup


class CameraWorkerTests(unittest.TestCase):
    def test_camera_read_exception_releases_failed_backend(self):
        camera = MagicMock()
        camera.isOpened.return_value = True
        camera.read.side_effect = setup.cv2.error("TEST_READ_FAILURE")
        with patch.object(setup.cv2, "VideoCapture", return_value=camera):
            with self.assertRaises(RuntimeError):
                setup.open_camera(0, "dshow")
        camera.release.assert_called_once()

    def test_camera_open_failure_is_reported(self):
        worker = setup.CameraWorker(b"mock", 0, "auto")
        with patch.object(setup, "create_landmarker") as factory:
            with patch.object(setup, "open_camera", side_effect=RuntimeError("TEST_CAMERA_FAILURE")):
                worker.run()
        self.assertEqual(worker.error, "TEST_CAMERA_FAILURE")
        self.assertEqual(worker.processed, 0)
        factory.return_value.__exit__.assert_called_once()

    def test_inference_failure_releases_camera(self):
        worker = setup.CameraWorker(b"mock", 0, "auto")
        camera = MagicMock()
        camera.getBackendName.return_value = "TEST"
        first_frame = np.zeros((12, 16, 3), dtype=np.uint8)
        with patch.object(setup, "create_landmarker") as factory:
            factory.return_value.__enter__.return_value.detect_for_video.side_effect = RuntimeError("TEST_INFERENCE_FAILURE")
            with patch.object(setup, "open_camera", return_value=(camera, first_frame)):
                worker.run()
        self.assertEqual(worker.error, "TEST_INFERENCE_FAILURE")
        camera.release.assert_called_once()

    def test_missing_person_publishes_empty_landmarks_and_releases_camera(self):
        worker = setup.CameraWorker(b"mock", 0, "auto")
        camera = MagicMock()
        camera.getBackendName.return_value = "TEST"
        first_frame = np.zeros((12, 16, 3), dtype=np.uint8)

        def detect(image, timestamp_ms):
            worker.stop_event.set()
            return SimpleNamespace(pose_landmarks=[])

        with patch.object(setup, "create_landmarker") as factory:
            factory.return_value.__enter__.return_value.detect_for_video.side_effect = detect
            with patch.object(setup, "open_camera", return_value=(camera, first_frame)):
                worker.run()
        frame, error, backend = worker.snapshot()
        self.assertEqual(error, "")
        self.assertEqual(backend, "TEST")
        self.assertEqual(frame.landmarks, ())
        self.assertEqual(frame.visible_count, 0)
        self.assertEqual(worker.processed, 1)
        self.assertEqual(worker.pose_frames, 0)
        camera.release.assert_called_once()

    def test_cancelled_start_does_not_open_camera(self):
        worker = setup.CameraWorker(b"mock", 0, "auto")
        worker.stop_event.set()
        with patch.object(setup, "open_camera") as open_camera:
            worker.run()
        open_camera.assert_not_called()


class InputValidationTests(unittest.TestCase):
    def test_hidden_and_out_of_frame_joints_are_not_drawn(self):
        point = SimpleNamespace(x=0.5, y=0.5, visibility=0.9, presence=0.9)
        self.assertTrue(setup.joint_visible(point))
        point.visibility = 0.2
        self.assertFalse(setup.joint_visible(point))
        point.visibility, point.presence = 0.9, 0.2
        self.assertFalse(setup.joint_visible(point))
        point.presence, point.x = 0.9, 1.1
        self.assertFalse(setup.joint_visible(point))

    def test_corrupt_model_is_rejected_before_loading(self):
        with tempfile.TemporaryDirectory(prefix="shadow-fighter-test-") as directory:
            path = Path(directory) / "invalid.task"
            path.write_bytes(b"not the downloaded model")
            with patch.object(setup, "MODEL_PATH", path):
                with self.assertRaises(RuntimeError):
                    setup.model_bytes()


if __name__ == "__main__":
    unittest.main()
