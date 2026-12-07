"""1인칭 복싱 연출. 카메라 판정과 피해 규칙을 바꾸지 않는 Pygame 렌더러."""

from dataclasses import dataclass
import math
import random

import pygame
from opponent_face import OpponentFace
from evasion_animation import PresetEvasion
from punch_animation import PresetPunch
from special_effects import draw_special_background, draw_special_contact
from knockout_animation import KnockoutAnimation, draw_dizzy_stars


def clamp(value):
    return max(0.0, min(1.0, value))


def mix(start, end, amount):
    return tuple(a + (b - a) * amount for a, b in zip(start, end))


def player_glove_pose(side, kind, extension, rest, target, preparation=0, recovering=False,
                      previous_kind=None, kind_blend=1.):
    """기술별 글러브 경로. 같은 손의 좌우 종류를 구분해 반대 방향으로 휘지 않는다."""
    if previous_kind is not None and kind_blend < 1:
        previous = player_glove_pose(side, previous_kind, extension, rest, target, preparation, recovering)
        current = player_glove_pose(side, kind, extension, rest, target, preparation, recovering)
        return (mix(previous[0], current[0], kind_blend),
                previous[1] + (current[1] - previous[1]) * kind_blend,
                previous[2] + (current[2] - previous[2]) * kind_blend)
    sign = -1 if side == "left" else 1
    wave = math.sin(math.pi * extension)
    rest = (rest[0] + sign * (32 if kind == "hook" else 5) * preparation,
            rest[1] + (55 if kind == "uppercut" else 5) * preparation)
    center = mix(rest, target, extension)
    tilt = -sign * (14 - 10 * extension)
    if kind == "hook":
        center = (center[0] + sign * 65 * wave * (1 - recovering), center[1] - 28 * wave)
        tilt += sign * 40 * extension
    elif kind == "uppercut":
        center = (center[0] + sign * 12 * wave, center[1] + 65 * wave * (1 - recovering))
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
    miss_offset: float = 0.0


@dataclass(frozen=True)
class OpponentBodyPose:
    chest_x: float
    chest_y: float
    hip_x: float
    hip_y: float
    shoulder_tilt: float


@dataclass(frozen=True)
class OpponentMove:
    load_fraction: float
    acceleration: float
    recovery_seconds: float
    load_body: OpponentBodyPose
    contact_body: OpponentBodyPose


OPPONENT_MOVES = {
    "jab": OpponentMove(.76, .90, .21, OpponentBodyPose(5, -1, 2, 0, 3),
                        OpponentBodyPose(-10, -4, -3, -1, -7)),
    "cross": OpponentMove(.67, 1.42, .26, OpponentBodyPose(13, 0, 5, 1, 8),
                          OpponentBodyPose(-24, 0, -10, -2, -12)),
    "hook": OpponentMove(.61, 1.18, .36, OpponentBodyPose(23, -3, 9, 2, 15),
                         OpponentBodyPose(-32, 1, -13, 1, -14)),
    "uppercut": OpponentMove(.64, 1.10, .34, OpponentBodyPose(12, 24, 6, 10, 11),
                             OpponentBodyPose(-16, -13, -6, -3, -10)),
}

EVASION_SLOW_SECONDS = .55
MISSED_PUNCH_RECOVERY_SECONDS = .22
EVASION_FEEDBACK_SECONDS = 1.05


@dataclass(frozen=True)
class WeaveViewPose:
    hand_x: float = 0.0
    hand_y: float = 0.0
    world_y: float = 0.0
    roll: float = 0.0


@dataclass(frozen=True)
class PlayerImpact:
    x: int = 0
    y: int = 0
    flash: int = 0


def opponent_pose(defense, now):
    """예고 후반에 뻗어 피해 판정 시각에 최대 크기에 도달한다."""
    move = OPPONENT_MOVES[defense.attack_kind]
    extension = preparation = miss_offset = 0.0
    if defense.phase == "WINDUP" and defense.impact_at is not None:
        progress = clamp(1 - (defense.impact_at - now) / defense.attack_windup)
        preparation = math.sin(clamp(progress / move.load_fraction) * math.pi / 2)
        extension = clamp((progress - move.load_fraction) / (1 - move.load_fraction)) ** move.acceleration
    elif defense.phase in ("RESULT", "OVER") and defense.last_result is not None and defense.result_until is not None:
        resolved_at = defense.result_until - defense.result_seconds
        age = max(0.0, now - resolved_at)
        result = defense.last_result
        recovery = move.recovery_seconds
        if result.evaded:
            # 팔을 뻗은 채로 천천히 옆을 스친 다음 짧게 회수한다.
            sweep = clamp(age / EVASION_SLOW_SECONDS)
            sweep = sweep * sweep * (3 - 2 * sweep)
            recovery = min(recovery, MISSED_PUNCH_RECOVERY_SECONDS)
            age -= EVASION_SLOW_SECONDS
        progress = clamp(age / recovery)
        extension = 1 - progress * progress * (3 - 2 * progress)
        if result.evaded and extension > 0:
            direction = -1 if result.evade_side == "right" else 1
            miss_offset = direction * 100 * sweep
    return AttackPose(defense.attack_side, defense.attack_kind, extension, preparation, miss_offset)


def opponent_body_pose(pose, now):
    move = OPPONENT_MOVES[pose.kind]
    sign = 1 if pose.side == "left" else -1
    loaded = pose.preparation * (1 - pose.extension)
    extended = pose.extension
    idle = 1 - .84 * max(loaded, extended)
    sway = math.sin(now * 3.2) * idle
    bounce = math.sin(now * 5.4) * idle
    load, contact = move.load_body, move.contact_body
    return OpponentBodyPose(
        8 * sway + sign * (load.chest_x * loaded + contact.chest_x * extended),
        4 * bounce + load.chest_y * loaded + contact.chest_y * extended,
        4 * sway + sign * (load.hip_x * loaded + contact.hip_x * extended),
        2 * bounce + load.hip_y * loaded + contact.hip_y * extended,
        3 * sway + sign * (load.shoulder_tilt * loaded + contact.shoulder_tilt * extended),
    )


def opponent_glove_path(kind, sign, extension, preparation, cx, offset, body_y=0, miss_offset=0):
    rest = (cx + sign * (74 + 8 * preparation), 355 + 10 * preparation + body_y)
    target = (349 + offset + sign * 18, 414)
    tilt = -sign * 10 * (1 - extension)
    arc = math.sin(math.pi * extension)
    if kind == "hook":
        rest = (rest[0] + sign * 66 * preparation, rest[1] - 22 * preparation)
        target = (349 + offset - sign * 42, 386)
        tilt += sign * (45 * extension - 19 * preparation * (1 - extension))
    elif kind == "uppercut":
        rest = (rest[0] + sign * 14 * preparation, rest[1] + 89 * preparation)
        target = (349 + offset - sign * 19, 361)
        tilt -= sign * (36 * extension + 14 * preparation * (1 - extension))
    center = mix(rest, target, extension)
    if kind == "hook":
        center = (center[0] + sign * 39 * arc, center[1] - 28 * arc)
    elif kind == "uppercut":
        center = (center[0] + sign * 13 * arc, center[1] + 60 * arc)
    center = (center[0] + miss_offset * extension, center[1] - abs(miss_offset) * .2 * extension)
    return center, tilt


class BoxingAnimation:
    def __init__(self):
        self.last_hit = -10.0
        self.opponent_evaded_at = -10.0
        self.counter_hit = False
        self.side = "right"
        self.kind = "straight"
        self.hit_times = {"left": -10.0, "right": -10.0}
        self.hit_kinds = {"left": "straight", "right": "straight"}
        self.punches = {side: PresetPunch(side) for side in ("left", "right")}
        self.pending_impacts = []
        self.particles = []
        self.face = OpponentFace()
        self.world_surface = None
        self.view = WeaveViewPose()
        self.view_at = None
        self.received_at = None
        self.received_side = "left"
        self.evaded_at = None
        self.evade_side = "left"
        self.evade_weaving = False
        self.evasion = PresetEvasion()
        self.scripted_punches = False
        self.special_active = False
        self.special_started_at = None
        self.special_step = 0
        self.special_impact_at = None
        self.special_impact_step = 0
        self.special_interrupted_at = None
        self.knockout = KnockoutAnimation()
        self.player_downed = False
        self.ko_sprite = self.ko_sprite_rect = self.ko_sprite_head = None
        self.opponent_head_2d = (349, 316)

    def start_knockout(self, now):
        # 일반 펀치의 피해는 화면상 접촉보다 먼저 확정되므로 마지막 접촉까지 기다린다.
        contact = max((impact[0] for impact in self.pending_impacts), default=now)
        self.knockout.start(max(now, contact))

    def finish_revival(self):
        self.knockout = KnockoutAnimation()
        self.player_downed = False
        self.ko_sprite = self.ko_sprite_rect = self.ko_sprite_head = None
        self.special_active = self.scripted_punches = False
        self.special_impact_at = None
        self.last_hit = self.opponent_evaded_at = -10.
        self.pending_impacts.clear()
        self.particles.clear()
        self.punches = {side: PresetPunch(side) for side in ("left", "right")}
        for punch in self.punches.values():
            punch.latched = True

    def start_special(self, now):
        self.special_started_at = now
        self.special_active = True
        self.special_impact_at = None
        self.special_interrupted_at = None
        self.punches = {side: PresetPunch(side) for side in ("left", "right")}
        self.pending_impacts.clear()

    def interrupt_special(self, now):
        self.special_active = self.scripted_punches = False
        self.special_impact_at = None
        self.special_interrupted_at = self.opponent_evaded_at = now
        self.pending_impacts.clear()
        self.particles.clear()
        self.punches = {side: PresetPunch(side) for side in ("left", "right")}
        for punch in self.punches.values():
            # 취소 전에 들어온 뻗기 상태로 같은 모션을 다시 시작하지 않는다.
            punch.latched = True

    def special_impact_strength(self, now):
        age = now - self.special_impact_at if self.special_impact_at is not None else -1
        hold = .20 if self.special_impact_step == 2 else .12
        return (1 - clamp((age - hold) / .48)) ** 2 if 0 <= age < hold + .48 else 0.

    def attack_shake(self, now):
        age = now - self.special_impact_at if self.special_impact_at is not None else -1
        if not 0 <= age < .32:
            return (0, 0)
        amount = (19 if self.special_impact_step == 2 else 11) * (1 - age / .32) ** 2
        direction = -1 if self.side == "right" else 1
        return (round(direction * amount * math.cos(age * 83)), round(amount * .55 * math.sin(age * 101)))

    def opponent_recoil(self, now):
        if self.special_impact_at == self.last_hit:
            return self.special_impact_strength(now)
        age = now - self.last_hit
        return math.sin(clamp(age / .38) * math.pi) if 0 <= age < .38 else 0.

    def receive_hit(self, now, side):
        self.received_at, self.received_side = now, side
        self.evaded_at = None

    def receive_evasion(self, now, side, weaving):
        self.evaded_at, self.evade_side, self.evade_weaving = now, side, weaving

    def evasion_strength(self, now):
        age = now - self.evaded_at if self.evaded_at is not None else -1
        if not 0 <= age < EVASION_FEEDBACK_SECONDS:
            return 0.0
        return 1 - clamp((age - .55) / (EVASION_FEEDBACK_SECONDS - .55))

    def player_impact(self, now):
        age = now - self.received_at if self.received_at is not None else -1
        if not 0 <= age < .24:
            return PlayerImpact()
        strength = (1 - age / .24) ** 2
        direction = -1 if self.received_side == "left" else 1
        return PlayerImpact(round(direction * 13 * strength * math.cos(72 * age)),
                            round(6 * strength * math.cos(60 * age)), round(104 * strength))

    def evasion_pose(self, dodge, now):
        if self.player_downed or self.knockout.started_at is not None:
            return self.evasion.sample(now)
        return self.evasion.update(now, dodge)

    def view_pose(self, dodge, now):
        pose = self.evasion_pose(dodge, now)
        target = WeaveViewPose(pose.lateral * 35, pose.duck * 30, -pose.duck * 16, pose.roll)
        dt = 1 / 60 if self.view_at is None else max(0, min(.1, now - self.view_at))
        alpha = 1 - math.exp(-dt / .035)
        self.view = WeaveViewPose(*(getattr(self.view, field) + alpha * (getattr(target, field) - getattr(self.view, field))
                                   for field in ("hand_x", "hand_y", "world_y", "roll")))
        self.view_at = now
        return self.view

    def hit(self, side, now, kind="straight", *, counter=False, timing=None):
        contact_at = self.punches[side].confirm(now, kind, timing=timing)
        self.pending_impacts.append((contact_at, side, kind, counter))
        self.hit_kinds[side] = kind
        self.hit_times[side] = now

    def show_impact(self, side, now, kind, counter):
        self.side, self.last_hit = side, now
        self.counter_hit = counter
        self.kind, self.hit_kinds[side] = kind, kind
        if self.special_active:
            self.special_impact_at, self.special_impact_step = now, self.special_step
        rng = random.Random(int(now * 1000))
        for _ in range(36 if self.special_active else 14):
            angle, speed = rng.uniform(0, math.tau), rng.uniform(70, 290) if self.special_active else rng.uniform(45, 170)
            self.particles.append([349.0, 317.0, math.cos(angle) * speed,
                                   math.sin(angle) * speed, .28])

    def extension(self, side, status, now):
        return self.player_punch(side, status, now).extension

    def player_punch(self, side, status, now):
        if self.player_downed or self.scripted_punches or self.knockout.started_at is not None:
            return self.punches[side].sample(now)
        return self.punches[side].update(now, status)

    def punch_kind(self, side, status, now):
        return self.player_punch(side, status, now).kind

    def update(self, dt, now=None):
        for particle in self.particles:
            particle[0] += particle[2] * dt
            particle[1] += particle[3] * dt
            particle[3] += 100 * dt
            particle[4] -= dt
        self.particles = [particle for particle in self.particles if particle[4] > 0]
        impacts = []
        if now is not None:
            waiting = []
            for contact_at, side, kind, counter in sorted(self.pending_impacts):
                if now >= contact_at:
                    self.show_impact(side, contact_at, kind, counter)
                    impacts.append(side)
                else:
                    waiting.append((contact_at, side, kind, counter))
            self.pending_impacts = waiting
        return impacts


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


def draw_standing_opponent(screen, animation, pose, now, offset, evade_offset=(0, 0)):
    age = now - animation.last_hit
    recoil = animation.opponent_recoil(now)
    direction = -1 if animation.side == "right" else 1
    body = opponent_body_pose(pose, now)
    evade_x, evade_y = evade_offset
    center_x = 349 + offset
    chest_y = body.chest_y + evade_y
    hip_y = body.hip_y + evade_y * .4
    power = 2 if animation.special_impact_strength(now) else 1
    chest_x = center_x + body.chest_x + evade_x + direction * recoil * 13 * power
    hip_x = center_x + body.hip_x + evade_x * .6
    head_x, head_y = chest_x + direction * recoil * 6, 316 + chest_y + recoil * 5
    animation.opponent_head_2d = (head_x, head_y)

    def torso_point(x, y):
        shoulder_weight = clamp((488 - y) / 105)
        center = hip_x + (chest_x - hip_x) * shoulder_weight
        drop = hip_y + (chest_y - hip_y) * shoulder_weight
        tilt = body.shoulder_tilt * (x / 72) * shoulder_weight
        return center + x, y + drop + tilt

    skin, light, shadow = (168, 105, 77), (205, 140, 101), (119, 70, 61)
    outline = (28, 25, 37)
    torso = [torso_point(x, y) for x, y in ((-63, 383), (60, 383), (88, 425),
                                          (62, 488), (-63, 488), (-87, 425))]
    pygame.draw.polygon(screen, outline, torso, 0)
    pygame.draw.polygon(screen, skin, [(x, y + 4) for x, y in torso])
    pygame.draw.polygon(screen, shadow, [torso_point(x, y) for x, y in ((35, 397), (81, 424), (58, 486), (30, 486))])
    pygame.draw.line(screen, shadow, torso_point(0, 408), torso_point(0, 468), 3)
    for dx in (-1, 1):
        pygame.draw.line(screen, light, torso_point(dx * 12, 414), torso_point(dx * 48, 411), 3)
    waist_y = 479 + hip_y
    pygame.draw.polygon(screen, (37, 91, 147), [(hip_x - 63, waist_y), (hip_x + 63, waist_y),
                                               (hip_x + 79, 568), (hip_x - 80, 568)])
    pygame.draw.rect(screen, (216, 224, 223), (hip_x - 64, waist_y, 128, 16), border_radius=3)
    pygame.draw.line(screen, (20, 48, 86), (hip_x, waist_y + 23), (hip_x, 568), 5)
    limb(screen, (head_x, head_y + 52), torso_point(0, 390), 39, skin)
    if not animation.face.draw(screen, head_x, head_y, direction * recoil * 8 - body.shoulder_tilt * .38):
        draw_default_head(screen, head_x, head_y, recoil)
    attacking = None
    # 상대의 해부학적 왼손은 화면 오른쪽에 보인다.
    for side, sign in (("right", -1), ("left", 1)):
        active = pose.side == side
        extension = pose.extension if active else 0.0
        preparation = pose.preparation if active else 0.0
        kind = pose.kind if active else "jab"
        loaded = preparation * (1 - extension)
        shoulder = torso_point(sign * 66, 397)
        elbow_x, elbow_y = (99 - 38 * extension), 447 - 23 * extension
        if kind == "hook":
            elbow_x += 26 * loaded
            elbow_y -= 17 * math.sin(math.pi * extension)
        elif kind == "uppercut":
            elbow_y += 19 * loaded - 12 * extension
        elbow = torso_point(sign * elbow_x, elbow_y)
        center, tilt = opponent_glove_path(kind, sign, extension, preparation, chest_x, offset,
                                          chest_y + .6 * sign * body.shoulder_tilt,
                                          pose.miss_offset if active else 0)
        limb(screen, shoulder, elbow, 34, skin)
        limb(screen, elbow, center, 29 + 12 * extension, light)
        if extension > .10:
            attacking = (center, 59 + 60 * extension, tilt)
        else:
            glove(screen, center, 59, (222, 76, 71), tilt)
    return attacking


def draw_opponent(screen, animation, pose, now, offset, evade_offset=(0, 0)):
    if not animation.knockout.active(now):
        return draw_standing_opponent(screen, animation, pose, now, offset, evade_offset)
    if animation.ko_sprite is None:
        source = pygame.Surface(screen.get_size(), pygame.SRCALPHA)
        incoming = draw_standing_opponent(source, animation, pose, now, offset, evade_offset)
        if incoming:
            center, size, tilt = incoming
            glove(source, center, size, (236, 84, 70), tilt)
        bounds = source.get_bounding_rect()
        animation.ko_sprite = source.subsurface(bounds).copy()
        animation.ko_sprite_rect = bounds
        animation.ko_sprite_head = animation.opponent_head_2d
    fall = animation.knockout.sample(now)
    bounds = animation.ko_sprite_rect
    angle = -78 * fall.fall
    rotated = pygame.transform.rotate(animation.ko_sprite, angle)
    fit = min(1., 510 / max(1, rotated.get_width()), 204 / max(1, rotated.get_height()))
    scale = 1 + (fit - 1) * fall.fall
    tile = pygame.transform.smoothscale(rotated, (max(1, round(rotated.get_width() * scale)),
                                                  max(1, round(rotated.get_height() * scale))))
    center = mix(bounds.center, (349 + offset, 440), fall.fall)
    screen.blit(tile, tile.get_rect(center=center))
    dx = animation.ko_sprite_head[0] - bounds.centerx
    dy = animation.ko_sprite_head[1] - bounds.centery
    theta = math.radians(angle)
    head = (center[0] + scale * (math.cos(theta) * dx + math.sin(theta) * dy),
            center[1] + scale * (-math.sin(theta) * dx + math.cos(theta) * dy))
    draw_dizzy_stars(screen, (head[0], head[1] - 32), now - animation.knockout.started_at, fall.stars, scale=.8)
    return None


def draw_boxing_scene(screen, animation, now, arms, dodge, guard, defense, evade_offset=(0, 0)):
    rect = pygame.Rect(44, 231, 610, 319)
    previous_clip = screen.get_clip()
    screen.set_clip(rect)
    try:
        evasion = animation.evasion_pose(dodge, now)
        offset = -evasion.lateral * 80
        motion = animation.view_pose(dodge, now)
        impact = animation.player_impact(now)
        shake_x, shake_y = animation.attack_shake(now)
        view_x, view_y = impact.x + shake_x, round(motion.world_y) + impact.y + shake_y
        pose = opponent_pose(defense, now)
        if animation.world_surface is None or animation.world_surface.get_size() != screen.get_size():
            animation.world_surface = pygame.Surface(screen.get_size(), pygame.SRCALPHA)
        world = animation.world_surface
        # 위빙과 피격 흔들림을 그릴 여유를 좌우와 위아래에 확보한다.
        world.set_clip(rect.inflate(36, 40))
        draw_ring(world, rect.inflate(36, 40), offset, now)
        draw_special_background(world, animation, now, rect, (349 + offset, 317))
        incoming = draw_opponent(world, animation, pose, now, offset, evade_offset)
        screen.blit(world, (view_x, view_y))
        # 플레이어 글러브는 해부학적 실제 좌우를 그대로 화면에 표시한다.
        for side, sign, color in (("left", -1, (49, 184, 188)), ("right", 1, (226, 89, 132))):
            punch = animation.player_punch(side, arms[side], now)
            extension = punch.extension
            # 회피 모션의 팔 자세도 실제 머리 좌표와 분리해 얼굴 가까이에 고정한다.
            guarding = True
            rest = (349 + sign * (164 if not guarding else 97) + motion.hand_x + view_x * .5,
                    (521 if not guarding else 446) + motion.hand_y + impact.y + 110 * animation.knockout.sample(now).fall)
            target = (349 + sign * 24 + offset + view_x, 321 + view_y)
            kind = punch.kind
            upper_weight = (float(kind == "uppercut") * punch.kind_blend
                            + float(punch.previous_kind == "uppercut") * (1 - punch.kind_blend))
            target = (target[0], target[1] + 18 * upper_weight)
            center, size, tilt = player_glove_pose(side, kind, extension, rest, target,
                                                 punch.preparation, punch.recovering,
                                                 punch.previous_kind, punch.kind_blend)
            wrist = (349 + sign * 219 + motion.hand_x, 620 + motion.hand_y)
            limb(screen, wrist, (center[0], center[1] + 40), 56 - 20 * extension, (172, 126, 99))
            glove(screen, center, size, color, tilt + motion.roll * (1 - extension))
        if incoming:
            center, size, tilt = incoming
            glove(screen, (center[0] + view_x, center[1] + view_y), size, (236, 84, 70), tilt)
        for x, y, vx, vy, life in animation.particles:
            color = (255, 210, 137) if animation.side == "right" else (123, 248, 235)
            pygame.draw.line(screen, color, (x + offset + view_x, y + view_y),
                             (x + offset + view_x - vx * .035, y + view_y - vy * .035), max(1, round(life * 12)))
        draw_special_contact(screen, animation, now, rect, (349 + offset + view_x, 317 + view_y))
        result = defense.last_result
        if impact.flash:
            overlay = pygame.Surface(rect.size, pygame.SRCALPHA)
            overlay.fill((221, 36, 54, impact.flash // 2))
            pygame.draw.rect(overlay, (255, 67, 85, impact.flash * 2), overlay.get_rect(), 10)
            screen.blit(overlay, rect)
        elif animation.evasion_strength(now):
            strength = animation.evasion_strength(now)
            overlay = pygame.Surface(rect.size, pygame.SRCALPHA)
            overlay.fill((43, 218, 216, round(22 * strength)))
            pygame.draw.rect(overlay, (92, 247, 227, round(215 * strength)), overlay.get_rect(), 6, border_radius=12)
            # 회피한 방향 쪽에 더 굵은 빛을 남긴다.
            edge_x = 8 if animation.evade_side == "left" else rect.width - 12
            pygame.draw.line(overlay, (162, 255, 239, round(240 * strength)),
                             (edge_x, 65), (edge_x, rect.height - 35), 5)
            screen.blit(overlay, rect)
        elif result is not None and result.blocked and defense.phase in ("RESULT", "OVER") and defense.result_until is not None:
            age = now - (defense.result_until - defense.result_seconds)
            if age < .18:
                overlay = pygame.Surface(rect.size, pygame.SRCALPHA)
                pygame.draw.rect(overlay, (87, 229, 211, round(150 * (1 - clamp(age / .18)))), overlay.get_rect(), 7)
                screen.blit(overlay, rect)
    finally:
        screen.set_clip(previous_clip)
