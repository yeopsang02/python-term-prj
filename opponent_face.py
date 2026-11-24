"""PC 안의 선택적 얼굴 PNG를 불러온다. 파일이 없으면 기본 얼굴을 사용한다."""

from pathlib import Path
import sys

import pygame


FACE_PATH = Path(__file__).resolve().parent / "assets" / "local" / "opponent.png"


class OpponentFace:
    def __init__(self, path=FACE_PATH):
        self.path = Path(path)
        self.attempted = False
        self.image = None

    def _load(self):
        self.attempted = True
        if not self.path.is_file():
            return
        try:
            # 파일 객체를 사용해 Windows 한글 경로도 지원한다.
            with self.path.open("rb") as stream:
                source = pygame.image.load(stream, self.path.name).convert_alpha()
            bounds = source.get_bounding_rect(min_alpha=8)
            if not bounds.width or not bounds.height:
                return
            source = source.subsurface(bounds)
            height = min(132, round(126 * bounds.height / bounds.width))
            size = (max(1, round(height * bounds.width / bounds.height)), max(1, height))
            self.image = pygame.transform.smoothscale(source, size)
        except (OSError, pygame.error, ValueError) as error:
            print(f"FACE_ASSET_UNAVAILABLE: {error}", file=sys.stderr, flush=True)

    def draw(self, screen, cx, cy, tilt=0):
        if not self.attempted:
            self._load()
        if self.image is None:
            return False
        image = pygame.transform.rotate(self.image, tilt) if abs(tilt) > .05 else self.image
        # 턱 아래를 목에 맞추고 머리 중심을 기준으로 피격 반동을 표현한다.
        center = (round(cx), round(cy + 55 - self.image.get_height() / 2))
        screen.blit(image, image.get_rect(center=center))
        return True
