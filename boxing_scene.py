"""1인칭 복싱 연출. 카메라 판정과 피해 규칙을 바꾸지 않는 Pygame 렌더러."""

from dataclasses import dataclass
import math
import random

import pygame
from opponent_face import OpponentFace


def clamp(value):
    return max(0.0, min(1.0, value))


def mix(start, end, amount):
    return tuple(a + (b - a) * amount for a, b in zip(start, end))


def player_glove_pose(side, kind, extension, rest, target):
    """기술별 글러브 경로. 같은 손의 좌우 종류를 구분해 반대 방향으로 휘지 않는다."""
    sign = -1 if side == "left" else 1
    wave = math.sin(math.pi * extension)
    center = mix(rest, target, extension)
    tilt = -sign * (14 - 10 * extension)
    if kind == "hook":
        center = (center[0] + sign * 65 * wave, center[1] - 28 * wave)
        tilt += sign * 40 * extension
    elif kind == "uppercut":
        center = (center[0] + sign * 12 * wave, center[1] + 65 * wave)
        tilt -= sign * 22 * extension
    elif side == "left":
        center = (center[0] - 22 * wave, center[1])
    return center, 105 - 42 * extension, tilt


@dataclass(frozen=True)
class AttackPose:
    side: str
    kind: str
    extension: float = 0.0
    preparation: float = 0.0


@dataclass(frozen=True)
class WeaveViewPose:
    hand_x: float = 0.0
    hand_y: float = 0.0
    world_y: float = 0.0
    roll: float = 0.0


def weave_view_pose(dodge):
    """실제 위빙 진행에 맞춘 작은 U자 곡선. 판정 상태를 바꾸지 않는다."""
    if not dodge.tracked or dodge.calibration < 1 or not dodge.weaving or dodge.weave_origin not in ("left", "right"):
        return WeaveViewPose()
    origin_sign = 1 if dodge.weave_origin == "left" else -1
    progress = clamp((dodge.threshold - dodge.offset * origin_sign) / (2 * dodge.threshold))
    wave = math.sin(math.pi * progress)
    depth = clamp(dodge.vertical / .22)
    return WeaveViewPose(origin_sign * 14 * wave, 12 * wave * depth,
                         -7 * wave * depth, origin_sign * 3.5 * wave)


def opponent_pose(defense, now):
    """예고 마지막 0.35초에 뻗어 피해 판정 시각에 최대 크기에 도달한다."""
    extension = preparation = 0.0
    if defense.phase == "WINDUP" and defense.impact_at is not None:
        progress = clamp(1 - (defense.impact_at - now) / defense.windup)
        preparation = math.sin(clamp(progress / .65) * math.pi / 2)
        extension = clamp((progress - .65) / .35) ** 1.6
    elif defense.phase in ("RESULT", "OVER") and defense.last_result is not None:
        resolved_at = defense.result_until - .8
        extension = 1 - clamp((now - resolved_at) / .26)
    return AttackPose(defense.attack_side, defense.attack_kind, extension, preparation)


class BoxingAnimation:
    def __init__(self):
        self.last_hit = -10.0
        self.side = "right"
        self.kind = "straight"
        self.hit_times = {"left": -10.0, "right": -10.0}
        self.hit_kinds = {"left": "straight", "right": "straight"}
        self.particles = []
        self.face = OpponentFace()
        self.world_surface = None
        self.view = WeaveViewPose()
        self.view_at = None

    def view_pose(self, dodge, now):
        target = weave_view_pose(dodge)
        dt = 1 / 60 if self.view_at is None else max(0, min(.1, now - self.view_at))
        alpha = 1 - math.exp(-dt / .08)
        self.view = WeaveViewPose(*(getattr(self.view, field) + alpha * (getattr(target, field) - getattr(self.view, field))
                                   for field in ("hand_x", "hand_y", "world_y", "roll")))
        self.view_at = now
        return self.view

    def hit(self, side, now, kind="straight"):
        self.side, self.last_hit = side, now
        self.kind, self.hit_kinds[side] = kind, kind
        self.hit_times[side] = now
        rng = random.Random(int(now * 1000))
        for _ in range(14):
            angle, speed = rng.uniform(0, math.tau), rng.uniform(45, 170)
            self.particles.append([349.0, 317.0, math.cos(angle) * speed,
                                   math.sin(angle) * speed, .28])

    def extension(self, side, status, now):
        # 각 손을 따로 관리해 잽 직후 크로스의 연출이 앞 손을 덮어쓰지 않는다.
        observed = (clamp(status.progress / .60)
                    if status.state in ("EXTENDING", "EXTENDED", "RETURNING") else 0.0)
        age = now - self.hit_times[side]
        flash = 1 - clamp((age - .045) / .14) if age >= 0 else 0.0
        value = max(observed, flash)
        if self.punch_kind(side, status, now) != "straight" and 0 <= age < .07:
            value *= 1 - (1 - age / .07) ** 2
        return value

    def punch_kind(self, side, status, now):
        return self.hit_kinds[side] if 0 <= now - self.hit_times[side] < .185 else getattr(status, "kind", "straight")

    def update(self, dt):
        for particle in self.particles:
            particle[0] += particle[2] * dt
            particle[1] += particle[3] * dt
            particle[3] += 100 * dt
            particle[4] -= dt
        self.particles = [particle for particle in self.particles if particle[4] > 0]


def limb(surface, start, end, width, color):
    a, b = tuple(map(round, start)), tuple(map(round, end))
    pygame.draw.line(surface, (25, 24, 38), a, b, round(width + 6))
    pygame.draw.circle(surface, (25, 24, 38), a, round(width / 2 + 3))
    pygame.draw.circle(surface, (25, 24, 38), b, round(width / 2 + 3))
    pygame.draw.line(surface, color, a, b, round(width))
    pygame.draw.circle(surface, color, a, round(width / 2))
    pygame.draw.circle(surface, color, b, round(width / 2))


def glove(surface, center, size, color, tilt=0):
    """외부 소재 없는 자체 도형. 손목·엄지·봉제선으로 방향을 보여준다."""
    size = max(12, round(size))
    tile = pygame.Surface((size * 2, size * 2), pygame.SRCALPHA)
    rect = pygame.Rect(round(size * .40), round(size * .22), round(size * 1.15), round(size * 1.05))
    shade = tuple(max(0, c - 48) for c in color)
    light = tuple(min(255, c + 38) for c in color)
    pygame.draw.rect(tile, (20, 23, 35), rect.inflate(7, 7), border_radius=round(size * .38))
    pygame.draw.rect(tile, shade, rect, border_radius=round(size * .36))
    pygame.draw.ellipse(tile, color, (size * .40, size * .22, size * 1.02, size * .80))
    pygame.draw.ellipse(tile, light, (size * .55, size * .34, size * .53, size * .17))
    pygame.draw.ellipse(tile, shade, (size * 1.18, size * .76, size * .40, size * .47))
    pygame.draw.arc(tile, light, (size * .54, size * .48, size * .75, size * .48), 3.4, 5.8, max(1, size // 30))
    pygame.draw.rect(tile, (23, 33, 50), (size * .62, size * 1.16, size * .80, size * .33), border_radius=max(2, size // 12))
    pygame.draw.line(tile, (216, 228, 230), (size * .73, size * 1.30), (size * 1.30, size * 1.30), max(2, size // 18))
    tile = pygame.transform.rotate(tile, tilt)
    surface.blit(tile, tile.get_rect(center=tuple(map(round, center))))


def draw_ring(screen, rect, offset, now):
    pygame.draw.rect(screen, (19, 27, 43), rect)
    # 관객석 배치는 프레임마다 바뀌지 않게 고정한다.
    for i in range(35):
        x = rect.x + 10 + (i * 47) % rect.width
        y = rect.y + 14 + (i * 17) % 65
        pygame.draw.circle(screen, (37 + i % 3 * 7, 44, 63), (x, y), 6)
    pygame.draw.polygon(screen, (35, 57, 77), [(rect.left, 417), (rect.right, 417),
                                             (rect.right, rect.bottom), (rect.left, rect.bottom)])
    for y, color in ((359, (156, 57, 75)), (396, (189, 198, 211)), (433, (55, 110, 151))):
        pygame.draw.line(screen, (8, 15, 26), (rect.left, y + 4), (rect.right, y + 4), 6)
        pygame.draw.line(screen, color, (rect.left, y), (rect.right, y), 4)
    for x in (rect.left + 23 + offset / 3, rect.right - 23 + offset / 3):
        pygame.draw.line(screen, (66, 83, 103), (round(x), 326), (round(x), rect.bottom), 12)
        pygame.draw.rect(screen, (32, 42, 61), (round(x - 12), 347, 24, 94), border_radius=6)
    pygame.draw.ellipse(screen, (23, 42, 60), (198 + offset, 515, 310, 28))


def draw_default_head(screen, cx, cy, recoil):
    skin, light, shadow = (168, 105, 77), (205, 140, 101), (119, 70, 61)
    outline = (28, 25, 37)
    pygame.draw.ellipse(screen, outline, (cx - 49, cy - 60, 98, 120))
    pygame.draw.ellipse(screen, skin, (cx - 45, cy - 56, 90, 110))
    pygame.draw.ellipse(screen, light, (cx - 35, cy - 44, 58, 80))
    # 피격 순간 눈을 감는 표정으로 타격 반응을 보강한다.
    pygame.draw.ellipse(screen, (30, 25, 34), (cx - 46, cy - 62, 93, 43))
    pygame.draw.polygon(screen, (30, 25, 34), [(cx - 45, cy - 40), (cx - 41, cy - 5),
                                             (cx - 28, cy - 35), (cx + 33, cy - 34), (cx + 44, cy - 7), (cx + 45, cy - 40)])
    for dx in (-1, 1):
        pygame.draw.line(screen, outline, (cx + dx * 11, cy - 12), (cx + dx * 29, cy - 17), 5)
        if recoil > .3:
            pygame.draw.line(screen, outline, (cx + dx * 11, cy), (cx + dx * 27, cy + 3), 3)
        else:
            pygame.draw.ellipse(screen, (241, 227, 203), (cx + dx * 21 - 7, cy - 5, 14, 9))
            pygame.draw.circle(screen, outline, (round(cx + dx * 20), round(cy)), 3)
    pygame.draw.line(screen, shadow, (cx + 2, cy + 2), (cx - 4, cy + 19), 4)
    pygame.draw.line(screen, outline, (cx - 14, cy + 31), (cx + 14, cy + 31), 4)
    pygame.draw.line(screen, light, (cx - 9, cy + 37), (cx + 10, cy + 37), 2)


def draw_opponent(screen, animation, pose, now, offset):
    age = now - animation.last_hit
    recoil = math.sin(clamp(age / .38) * math.pi) if 0 <= age < .38 else 0.0
    direction = -1 if animation.side == "right" else 1
    sway = math.sin(now * 2.6) * 3
    cx, cy = 349 + offset + sway + direction * recoil * 19, 316 + recoil * 5
    twist = (1 if pose.side == "left" else -1) * pose.extension
    skin, light, shadow = (168, 105, 77), (205, 140, 101), (119, 70, 61)
    outline = (28, 25, 37)
    torso = [(cx - 63 + twist * 8, 383), (cx + 60 + twist * 8, 383),
             (cx + 88, 425), (cx + 62, 488), (cx - 63, 488), (cx - 87, 425)]
    pygame.draw.polygon(screen, outline, torso, 0)
    pygame.draw.polygon(screen, skin, [(x, y + 4) for x, y in torso])
    pygame.draw.polygon(screen, shadow, [(cx + 35, 397), (cx + 81, 424), (cx + 58, 486), (cx + 30, 486)])
    pygame.draw.line(screen, shadow, (cx, 408), (cx, 468), 3)
    for dx in (-1, 1):
        pygame.draw.line(screen, light, (cx + dx * 12, 414), (cx + dx * 48, 411), 3)
    pygame.draw.polygon(screen, (37, 91, 147), [(cx - 63, 479), (cx + 63, 479),
                                               (cx + 79, 549), (cx - 80, 549)])
    pygame.draw.rect(screen, (216, 224, 223), (cx - 64, 479, 128, 16), border_radius=3)
    pygame.draw.line(screen, (20, 48, 86), (cx, 502), (cx, 548), 5)
    limb(screen, (cx, 368), (cx, 390), 39, skin)
    if not animation.face.draw(screen, cx, cy, direction * recoil * 8):
        draw_default_head(screen, cx, cy, recoil)
    attacking = None
    # 상대의 해부학적 왼손은 화면 오른쪽. 정통 자세의 왼손 잽·오른손 크로스.
    for side, sign in (("right", -1), ("left", 1)):
        extension = pose.extension if pose.side == side else 0.0
        preparation = pose.preparation if pose.side == side else 0.0
        shoulder = (cx + sign * 66, 397)
        elbow = (cx + sign * (99 - 38 * extension), 447 - 23 * extension)
        rest = (cx + sign * (74 + 8 * preparation), 355 + 10 * preparation)
        target = (349 + offset + sign * 18, 414)
        center = mix(rest, target, extension)
        limb(screen, shoulder, elbow, 34, skin)
        limb(screen, elbow, center, 29 + 12 * extension, light)
        if extension > .10:
            attacking = (center, 59 + 60 * extension, -sign * 9 * (1 - extension))
        else:
            glove(screen, center, 59, (222, 76, 71), -sign * 10)
    return attacking


def draw_boxing_scene(screen, animation, now, arms, dodge, guard, defense):
    rect = pygame.Rect(44, 231, 610, 319)
    previous_clip = screen.get_clip()
    screen.set_clip(rect)
    try:
        offset = 28 if dodge.active and dodge.state == "LEFT" else -28 if dodge.active and dodge.state == "RIGHT" else 0
        if dodge.weaving:
            offset = 28 * max(-1, min(1, dodge.offset / dodge.threshold))
        motion = animation.view_pose(dodge, now)
        view_y = round(motion.world_y)
        pose = opponent_pose(defense, now)
        if animation.world_surface is None or animation.world_surface.get_size() != screen.get_size():
            animation.world_surface = pygame.Surface(screen.get_size(), pygame.SRCALPHA)
        world = animation.world_surface
        # 넉넉한 가장자리를 그려 시점이 위아래로 움직여도 빈 틈이 보이지 않는다.
        world.set_clip(rect.inflate(0, 40))
        draw_ring(world, rect.inflate(0, 40), offset, now)
        incoming = draw_opponent(world, animation, pose, now, offset)
        screen.blit(world, (0, view_y))
        # 플레이어 글러브는 해부학적 실제 좌우를 그대로 화면에 표시한다.
        for side, sign, color in (("left", -1, (49, 184, 188)), ("right", 1, (226, 89, 132))):
            extension = animation.extension(side, arms[side], now)
            # 회피 중에는 실제 양손 자세가 가드여도 게임 가드 모션은 표시하지 않는다.
            guarding = guard.active and not dodge.active
            rest = (349 + sign * (164 if not guarding else 97) + motion.hand_x,
                    (521 if not guarding else 446) + motion.hand_y)
            target = (349 + sign * 24 + offset, 321 + view_y)
            kind = animation.punch_kind(side, arms[side], now)
            if kind == "uppercut":
                target = (target[0], target[1] + 18)
            center, size, tilt = player_glove_pose(side, kind, extension, rest, target)
            wrist = (349 + sign * 219 + motion.hand_x, 620 + motion.hand_y)
            limb(screen, wrist, (center[0], center[1] + 40), 56 - 20 * extension, (172, 126, 99))
            glove(screen, center, size, color, tilt + motion.roll * (1 - extension))
        if incoming:
            center, size, tilt = incoming
            glove(screen, (center[0], center[1] + view_y), size, (236, 84, 70), tilt)
        for x, y, vx, vy, life in animation.particles:
            color = (255, 210, 137) if animation.side == "right" else (123, 248, 235)
            pygame.draw.line(screen, color, (x + offset, y + view_y),
                             (x + offset - vx * .035, y + view_y - vy * .035), max(1, round(life * 12)))
        result = defense.last_result
        if result is not None and defense.phase in ("RESULT", "OVER"):
            age = now - (defense.result_until - .8)
            if age < .18:
                overlay = pygame.Surface(rect.size, pygame.SRCALPHA)
                color = (248, 73, 92) if result.damage else (87, 229, 211)
                pygame.draw.rect(overlay, (*color, round(150 * (1 - clamp(age / .18)))), overlay.get_rect(), 7)
                screen.blit(overlay, rect)
    finally:
        screen.set_clip(previous_clip)
