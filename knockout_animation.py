"""상대 KO의 넘어짐과 머리 주위 별. 경기 결과는 별도로 확정한다."""

from dataclasses import dataclass
import math

import pygame

from punch_animation import smooth


KO_FALL_SECONDS = 1.10
KO_RESULT_DELAY = 2.60
GET_UP_SECONDS = .85


@dataclass(frozen=True)
class KnockoutPose:
    fall: float = 0.
    stars: float = 0.


class KnockoutAnimation:
    def __init__(self):
        self.started_at = None
        self.rising_at = None

    def start(self, now):
        if self.started_at is None:
            self.started_at = now

    def active(self, now):
        return (self.started_at is not None and now >= self.started_at
                and (self.rising_at is None or now < self.rising_at + GET_UP_SECONDS))

    def get_up(self, now):
        if self.started_at is not None and self.rising_at is None:
            self.rising_at = now

    def sample(self, now):
        if not self.active(now):
            return KnockoutPose()
        if self.rising_at is not None and now >= self.rising_at:
            progress = smooth((now - self.rising_at) / GET_UP_SECONDS)
            return KnockoutPose(1 - progress, 1 - smooth((now - self.rising_at) / .4))
        age = now - self.started_at
        fall = 1. if now >= self.started_at + KO_FALL_SECONDS else smooth(age / KO_FALL_SECONDS)
        return KnockoutPose(fall, smooth((age - .65) / .35))

    def result_ready(self, now):
        return self.started_at is None or now >= self.started_at + KO_RESULT_DELAY


def draw_dizzy_stars(surface, center, age, strength, *, scale=1.):
    if strength <= 0:
        return
    layer = pygame.Surface((round(150 * scale), round(98 * scale)), pygame.SRCALPHA)
    cx, cy = layer.get_width() / 2, layer.get_height() * .60
    orbit_x, orbit_y = 47 * scale, 12 * scale
    pygame.draw.ellipse(layer, (255, 222, 114, round(100 * strength)),
                        (cx - orbit_x, cy - orbit_y, orbit_x * 2, orbit_y * 2), max(1, round(scale)))
    for index in range(3):
        angle = age * 3.8 + index * math.tau / 3
        x, y = cx + orbit_x * math.cos(angle), cy + orbit_y * math.sin(angle)
        radius = scale * (8 + 2 * math.sin(angle))
        points = []
        for vertex in range(10):
            theta = -math.pi / 2 + vertex * math.pi / 5 + .15 * math.sin(age * 5)
            r = radius if vertex % 2 == 0 else radius * .44
            points.append((x + r * math.cos(theta), y + r * math.sin(theta)))
        pygame.draw.polygon(layer, (255, 224, 91, round(255 * strength)), points)
        pygame.draw.polygon(layer, (255, 251, 207, round(255 * strength)), points, max(1, round(scale)))
    surface.blit(layer, (round(center[0] - cx), round(center[1] - cy)))
