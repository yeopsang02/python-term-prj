"""개인 얼굴 파일의 선택적 로드와 오류 시 기본 얼굴 복귀를 확인한다."""

import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pygame
from opponent_face import OpponentFace


class FaceTests(unittest.TestCase):
    def setUp(self):
        environment = patch.dict(os.environ, {"SDL_VIDEODRIVER": "dummy"})
        environment.start()
        self.addCleanup(environment.stop)
        pygame.display.init()
        pygame.display.set_mode((160, 180))
        self.addCleanup(pygame.display.quit)
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name) / "face.png"
        self.screen = pygame.Surface((160, 180), pygame.SRCALPHA)

    def test_missing_personal_file_uses_default_head(self):
        face = OpponentFace(self.path)
        self.assertFalse(face.draw(self.screen, 80, 70))
        self.assertTrue(face.attempted)

    def test_transparent_empty_file_uses_default_head(self):
        pygame.image.save(pygame.Surface((40, 40), pygame.SRCALPHA), str(self.path))
        self.assertFalse(OpponentFace(self.path).draw(self.screen, 80, 70))

    def test_transparent_portrait_loads_once_and_keeps_its_aspect_ratio(self):
        source = pygame.Surface((100, 200), pygame.SRCALPHA)
        pygame.draw.ellipse(source, (180, 130, 100), (10, 10, 80, 180))
        pygame.image.save(source, str(self.path))
        face = OpponentFace(self.path)
        with patch("opponent_face.pygame.image.load", wraps=pygame.image.load) as load:
            self.assertTrue(face.draw(self.screen, 80, 70))
            self.assertTrue(face.draw(self.screen, 80, 70, tilt=8))
            load.assert_called_once()
        self.assertAlmostEqual(face.image.get_width() / face.image.get_height(), 80 / 180, delta=.01)
        self.assertEqual(face.image.get_at((0, 0)).a, 0)

    def test_broken_image_does_not_crash_or_retry_each_frame(self):
        self.path.write_bytes(b"invalid test png")
        face = OpponentFace(self.path)
        with patch("opponent_face.pygame.image.load", wraps=pygame.image.load) as load:
            self.assertFalse(face.draw(self.screen, 80, 70))
            self.assertFalse(face.draw(self.screen, 80, 70))
            load.assert_called_once()


if __name__ == "__main__":
    unittest.main()
