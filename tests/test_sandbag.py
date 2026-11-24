"""실제 검출 상태 머신→게임 집계의 뻗기/회수 계약을 검사한다."""

import unittest
import os
from types import SimpleNamespace
from unittest.mock import patch

from punch_detector import PunchEvent
from sandbag_session import KeyboardInput, SandbagSession


class SandbagTests(unittest.TestCase):
    def setUp(self):
        self.session, self.now = SandbagSession(), 10.0
        self.input = KeyboardInput(self.now)

    def advance(self, frames, **held):
        for _ in range(frames):
            self.now += .02
            for event in self.input.update(self.now, .02, held):
                self.session.consume(event)

    def test_hit_occurs_before_release_and_holding_does_not_repeat(self):
        self.advance(30, right=True)
        self.assertEqual(self.session.hits, {"left": 0, "right": 1})
        self.assertEqual(self.session.returns["right"], 0)
        self.advance(30, right=True)
        self.assertEqual(self.session.total, 1)
        self.advance(20)
        self.assertEqual(self.session.returns["right"], 1)
        self.assertEqual(self.session.total, 1)

    def test_second_hit_requires_retraction(self):
        self.advance(15, right=True)
        self.advance(20)
        self.advance(15, right=True)
        self.assertEqual(self.session.hits["right"], 2)

    def test_both_arms_keep_independent_hits_and_returns(self):
        self.advance(15, right=True)
        self.advance(20)
        self.advance(15, left=True)
        self.advance(20)
        self.assertEqual(self.session.hits, {"left": 1, "right": 1})
        self.assertEqual(self.session.returns, {"left": 1, "right": 1})

    def test_replayed_or_old_event_cannot_add_a_hit(self):
        event = PunchEvent("right", "extended", 1, 2)
        self.assertTrue(self.session.consume(event))
        self.assertFalse(self.session.consume(event))
        self.assertFalse(self.session.consume(PunchEvent("right", "extended", 2, 1)))
        self.assertEqual(self.session.total, 1)

    def test_unmatched_or_duplicate_return_cannot_increment(self):
        self.session.consume(PunchEvent("right", "returned", 1, 1))
        self.assertEqual(self.session.returns["right"], 0)
        self.session.consume(PunchEvent("right", "extended", 2, 2))
        self.session.consume(PunchEvent("right", "returned", 3, 1))
        self.assertEqual(self.session.returns["right"], 0)
        self.session.consume(PunchEvent("right", "returned", 4, 2))
        self.session.consume(PunchEvent("right", "returned", 5, 2))
        self.assertEqual(self.session.returns["right"], 1)

    def test_tracking_loss_is_not_a_hit_or_return_and_guard_allows_recovery(self):
        self.advance(15, right=True)
        for _ in range(25):
            self.now += .02
            for event in self.input.detector.update(self.now, {"left": None, "right": None}):
                self.session.consume(event)
        self.assertEqual((self.session.total, sum(self.session.returns.values())), (1, 0))
        self.advance(25)
        self.advance(15, right=True)
        self.advance(20)
        self.assertEqual((self.session.hits["right"], self.session.returns["right"]), (2, 1))


class MissingPersonPreviewTests(unittest.TestCase):
    def test_camera_frame_without_person_renders_without_joint_index_errors(self):
        import play_sandbag as game
        with patch.dict(os.environ, {"SDL_VIDEODRIVER": "dummy"}):
            game.pygame.display.init()
            game.pygame.font.init()
            try:
                screen = game.pygame.display.set_mode((1100, 700))
                frame = SimpleNamespace(sequence=1, rgb=game.tracking.np.zeros((240, 320, 3), dtype="uint8"),
                                        pose=(), hands={}, fps=20)
                preview = game.CameraPreview()
                preview.draw(screen, frame, True, True, game.base.fonts(), False)
                self.assertEqual(preview.sequence, 1)
            finally:
                game.pygame.quit()


if __name__ == "__main__":
    unittest.main()
