"""Pygame 소프트웨어 투영으로 그리는 어깨 너머 3인칭 복싱 장면.

시각적 자세만 계산한다. 촬영 시각, 공격 판정과 라운드 상태는 변경하지 않는다.
"""

from dataclasses import dataclass, replace
from functools import lru_cache
import math

import cv2
import numpy as np
import pygame
import pygame.gfxdraw

from boxing_scene import clamp, mix, opponent_pose
from special_effects import draw_special_background, draw_special_contact
from knockout_animation import draw_dizzy_stars

PLAYER_ORIGIN = (-.40, 0, 0)
OPPONENT_ORIGIN = (.18, 0, .95)
UPPER_ARM_LENGTH = .31
FOREARM_LENGTH = .34
SPINE_LENGTH = .50
UPPER_LEG_LENGTH = .43
LOWER_LEG_LENGTH = .43
ANKLE_RISE = .06


def add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def mul(a, amount):
    return (a[0] * amount, a[1] * amount, a[2] * amount)


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])


def unit(a):
    return mul(a, 1 / max(.00001, math.sqrt(dot(a, a))))


def rotate_y(point, angle):
    if not angle:
        return point
    sine, cosine = math.sin(angle), math.cos(angle)
    return (point[0] * cosine + point[2] * sine, point[1],
            -point[0] * sine + point[2] * cosine)


def bend_limb(shoulder, requested_hand, pole, upper_length, lower_length):
    """두 뼈의 길이를 고정하고 굽히는 방향으로 중간 관절을 계산한다."""
    delta = sub(requested_hand, shoulder)
    requested_distance = math.sqrt(dot(delta, delta))
    axis = unit(delta) if requested_distance > .00001 else (0, 0, 1)
    distance = max(abs(upper_length - lower_length) + .001,
                   min(upper_length + lower_length - .008, requested_distance))
    hand = add(shoulder, mul(axis, distance))
    along = (upper_length ** 2 - lower_length ** 2 + distance ** 2) / (2 * distance)
    height = math.sqrt(max(0, upper_length ** 2 - along ** 2))
    bend = sub(pole, mul(axis, dot(pole, axis)))
    if dot(bend, bend) < .000001:
        fallback = (0, 1, 0) if abs(axis[1]) < .9 else (1, 0, 0)
        bend = sub(fallback, mul(axis, dot(fallback, axis)))
    elbow = add(shoulder, add(mul(axis, along), mul(unit(bend), height)))
    return elbow, hand


def bend_arm(shoulder, requested_hand, pole):
    return bend_limb(shoulder, requested_hand, pole, UPPER_ARM_LENGTH, FOREARM_LENGTH)


def torso_axes(yaw, up):
    forward = (math.sin(yaw), 0, math.cos(yaw))
    right = unit(cross(up, forward))
    return right, cross(right, up)


def torso_frame(point, yaw, up=(0, 1, 0)):
    """기울어진 몸통에 직교하는 어깨와 옷의 단면을 같은 좌표계로 그린다."""
    right, forward = torso_axes(yaw, up)
    return add(mul(right, point[0]), add(mul(up, point[1]), mul(forward, point[2])))


def face_normal(points):
    for i in range(1, len(points) - 1):
        normal = cross(sub(points[i], points[0]), sub(points[i + 1], points[0]))
        if dot(normal, normal) > 1e-14:
            return unit(normal)
    return (0, 0, 0)


KEY_LIGHT = unit((-.45, .85, -.40))
FILL_LIGHT = unit((.75, .35, .55))
HIGHLIGHT = unit((-.35, .68, -.65))


def shade(color, normal):
    # Warm overhead key, cool fill and a narrow highlight give curved surfaces volume.
    key = max(0, dot(normal, KEY_LIGHT))
    fill = max(0, dot(normal, FILL_LIGHT))
    gloss = max(0, dot(normal, HIGHLIGHT)) ** 18
    return tuple(max(0, min(255, round(value * (.48 + .54 * key + .22 * fill)
                                      + tint * gloss)))
                 for value, tint in zip(color, (35, 39, 43)))


@lru_cache(maxsize=128)
def ellipsoid_template(radius, color, sides, rows):
    """위치가 바뀌어도 같은 구체의 정점·면·조명 계산은 재사용한다."""
    vertices = []
    for row in range(rows + 1):
        latitude = -.5 * math.pi + math.pi * row / rows
        for i in range(sides):
            vertices.append((radius[0] * math.cos(latitude) * math.cos(i * math.tau / sides),
                             radius[1] * math.sin(latitude),
                             radius[2] * math.cos(latitude) * math.sin(i * math.tau / sides)))
    faces = []
    for row in range(rows):
        for i in range(sides):
            j = (i + 1) % sides
            indices = (row * sides + i, row * sides + j, (row + 1) * sides + j, (row + 1) * sides + i)
            normal = mul(face_normal([vertices[index] for index in indices]), -1)
            faces.append((indices, shade(color, normal), normal))
    return tuple(vertices), tuple(faces)


class ArenaCamera:
    def __init__(self, size):
        self.size = size
        self.eye = (.55, 2.20, -2.70)
        self.forward = unit(sub((.05, 1.15, 1.4), self.eye))
        self.right = unit(cross((0, 1, 0), self.forward))
        self.up = cross(self.forward, self.right)
        self.focal = size[0] * .94
        self.shake = (0, 0)

    def project(self, point):
        relative = sub(point, self.eye)
        depth = dot(relative, self.forward)
        if depth <= .15:
            return None
        return (self.size[0] * .54 + self.focal * dot(relative, self.right) / depth + self.shake[0],
                self.size[1] * .50 - self.focal * dot(relative, self.up) / depth + self.shake[1], depth)


class Mesh:
    """깊이 순서로 면과 얼굴 이미지를 함께 그리는 작은 메시 배치."""

    def __init__(self, *, cull=False, viewpoint=None):
        self.faces = []
        self.images = []
        self.normals = []
        self.cull = cull
        self.viewpoint = viewpoint

    def face(self, points, color, *, lit=True):
        normal = face_normal(points)
        if self.cull and self.viewpoint is not None and dot(normal, sub(self.viewpoint, points[0])) <= 0:
            return
        if lit:
            color = shade(color, normal)
        self.faces.append((tuple(points), color))
        self.normals.append(normal)

    def tube(self, start, end, radius, color, end_radius=None, sides=9):
        axis = unit(sub(end, start))
        tangent = unit(cross(axis, (0, 1, 0) if abs(axis[1]) < .9 else (1, 0, 0)))
        bitangent = cross(axis, tangent)
        end_radius = radius if end_radius is None else end_radius
        rings = []
        for center, width in ((start, radius), (end, end_radius)):
            rings.append([add(center, add(mul(tangent, width * math.cos(i * math.tau / sides)),
                                          mul(bitangent, width * math.sin(i * math.tau / sides))))
                          for i in range(sides)])
        for i in range(sides):
            j = (i + 1) % sides
            self.face((rings[0][i], rings[0][j], rings[1][j], rings[1][i]), color)
        self.face(tuple(reversed(rings[0])), color)
        self.face(rings[1], color)

    def ellipsoid(self, center, radius, color, sides=12, rows=6, yaw=0, basis=None):
        template, faces = ellipsoid_template(tuple(radius), tuple(color), sides, rows)
        def orient(vector):
            if basis is None:
                return rotate_y(vector, yaw)
            return add(mul(basis[0], vector[0]), add(mul(basis[1], vector[1]), mul(basis[2], vector[2])))
        vertices = [add(center, orient(vertex)) for vertex in template]
        for indices, cached_color, normal in faces:
            normal = orient(normal) if yaw or basis else normal
            if (self.cull and self.viewpoint is not None
                    and dot(normal, sub(self.viewpoint, vertices[indices[0]])) <= 0):
                continue
            face_color = shade(color, normal) if yaw or basis else cached_color
            self.faces.append((tuple(vertices[index] for index in indices), face_color))
            self.normals.append(normal)

    def torso(self, lower, upper, lower_width, upper_width, depth, color, lower_yaw=0, upper_yaw=0,
              upper_up=(0, 1, 0)):
        rings = []
        for center, width, yaw, up in ((lower, lower_width, lower_yaw, (0, 1, 0)),
                                      (upper, upper_width, upper_yaw, upper_up)):
            right, forward = torso_axes(yaw, up)
            rings.append([add(center, add(mul(right, math.cos(i * math.tau / 8) * width),
                                          mul(forward, math.sin(i * math.tau / 8) * depth))) for i in range(8)])
        for i in range(8):
            j = (i + 1) % 8
            self.face((rings[1][i], rings[1][j], rings[0][j], rings[0][i]), color)
        self.face(tuple(reversed(rings[1])), color)

    def paint(self, surface, camera):
        items = []
        vertices = {}
        for (points, color), normal in zip(self.faces, self.normals):
            if self.cull and self.viewpoint is None and dot(normal, sub(camera.eye, points[0])) <= 0:
                continue
            projected = []
            for point in points:
                if point not in vertices:
                    vertices[point] = camera.project(point)
                projected.append(vertices[point])
            if any(point is None for point in projected):
                continue
            depth = sum(point[2] for point in projected) / len(projected)
            items.append((depth, [(round(point[0]), round(point[1])) for point in projected], color, None))
        for image, center, width, height in self.images:
            at = camera.project(center)
            if at is not None:
                size = (max(1, round(camera.focal * width / at[2])),
                        max(1, round(camera.focal * height / at[2])))
                items.append((at[2], (round(at[0]), round(at[1]), *size), None, image))
        items.sort(key=lambda item: item[0], reverse=True)
        for _, points, color, image in items:
            if image is not None:
                tile = pygame.transform.smoothscale(image, points[2:])
                surface.blit(tile, tile.get_rect(center=points[:2]))
            else:
                if self.cull and len(points) > 2:
                    pygame.gfxdraw.aapolygon(surface, points, color)
                pygame.draw.polygon(surface, color, points)


@dataclass(frozen=True)
class FighterPose:
    hip: tuple
    chest: tuple
    head: tuple
    shoulders: dict
    elbows: dict
    hands: dict
    feet: dict
    hip_yaw: float = 0
    chest_yaw: float = 0
    knees: dict | None = None
    ankles: dict | None = None
    glove_frames: dict | None = None


@dataclass(frozen=True)
class PunchStyle:
    turn: float
    dip: float
    shift_x: float
    shift_z: float
    rise: float
    target_y: float
    coil_x: float
    coil_y: float
    arc_x: float
    arc_y: float
    arc_z: float
    return_z: float
    hook_bend: float
    roll: float


def punch_style(kind, side, previous_kind=None, blend=1.):
    heavy = kind == "cross" or kind == "straight" and side == "left"
    if kind == "hook":
        style = PunchStyle(.88, .045, .50, .37, -.055, 1.76, .13, .025, .32, .025, -.11, 0, 1, .28)
    elif kind == "uppercut":
        style = PunchStyle(.68, .24, .50, .37, .025, 1.70, .03, .27, .09, -.31, .04, .04, 0, .28)
    else:
        style = PunchStyle(.72 if heavy else .34, .015, .50 if heavy else .32, .37 if heavy else .24,
                           -.055, 1.76, .03, .025, 0, 0, 0, 0, 0, .85)
    if previous_kind is not None and blend < 1:
        previous = punch_style(previous_kind, side)
        return PunchStyle(*(getattr(previous, name) * (1 - blend) + getattr(style, name) * blend
                            for name in PunchStyle.__dataclass_fields__))
    return style


def fighter_pose(*, player, now, extension=0, side="right", kind="straight", guarding=True,
                 duck=0, lateral=0, recoil=0, preparation=0, miss=0, recovering=False,
                 hit_side="right", hit_kind="straight", idle=1, punches=None):
    """무게 이동·골반·어깨 회전과 길이가 일정한 양팔로 복싱 자세를 만든다."""
    if punches is not None:
        extension = max(punch.extension for punch in punches.values())
        preparation = max(punch.preparation for punch in punches.values())
    extension, preparation, recoil = clamp(extension), clamp(preparation), clamp(recoil)
    facing = 1 if player else -1
    origin = PLAYER_ORIGIN if player else OPPONENT_ORIGIN
    bounce = .010 * math.sin(now * 4.2) * (1 - extension) if player else 0
    # 대기 중에는 체중·호흡·머리·양손의 박자를 조금씩 다르게 한다.
    # 준비·타격·피격이 커질수록 잔동작을 줄여 공격 도착 자세는 그대로 유지한다.
    idle_weight = 0 if player else clamp(idle) * (1 - max(extension, preparation, recoil)) ** 2
    weight_shift = math.sin(now * 1.65) * idle_weight
    breathing = math.sin(now * 3.3) * idle_weight
    head_sway = math.sin(now * 2.45) * idle_weight
    small_sway = math.sin(now * 2.9) * idle_weight
    channels = {}
    for hand in ("left", "right"):
        punch = punches[hand] if punches is not None else None
        hand_kind = punch.kind if punch else kind
        amount = punch.extension if punch else extension if hand == side else 0
        load = punch.preparation if punch else preparation if hand == side else 0
        returning = punch.recovering if punch else recovering
        drive = amount * amount * (3 - 2 * amount)
        windup = load * (1 - drive)
        if punches is None and player and not returning and hand == side:
            windup = max(windup, math.sin(math.pi * min(1, amount / .5)) * (1 - amount))
        style = punch_style(hand_kind, hand, punch.previous_kind if punch else None, punch.kind_blend if punch else 1)
        channels[hand] = (style, amount, drive, windup, returning)
    drive = 1 - math.prod(1 - channel[2] for channel in channels.values())
    dip = sum(c[0].dip * c[3] for c in channels.values())
    chest_turn = sum((-1 if hand == "left" else 1) * (c[0].turn * c[2] - .32 * c[3]) for hand, c in channels.items())
    hip_turn = sum((-1 if hand == "left" else 1) * (c[0].turn * c[2] * .44 - .10 * c[3]) for hand, c in channels.items())
    stance_yaw = -.16 if player else .16
    hit_sign = (-1 if hit_side == "right" else 1) * facing
    chest_yaw = stance_yaw - chest_turn + hit_sign * recoil * .32
    hip_yaw = stance_yaw * .55 - hip_turn
    chest_yaw += .055 * weight_shift + .020 * small_sway
    hip_yaw += .025 * weight_shift
    other_origin = OPPONENT_ORIGIN if player else PLAYER_ORIGIN
    shift_x = (other_origin[0] - origin[0]) * min(.55, sum(c[0].shift_x * c[2] for c in channels.values()))
    shift_z = facing * (min(.40, sum(c[0].shift_z * c[2] for c in channels.values()))
                        - .055 * sum(c[3] for c in channels.values()) - .11 * recoil)
    hip = add(origin, (lateral * .4 + shift_x * .34, .94 - duck - dip + bounce,
                       shift_z * .28))
    chest = add(origin, (lateral + shift_x + hit_sign * recoil * .045,
                         1.44 - duck - dip + bounce + sum(c[0].rise * c[2]
                                                                       for c in channels.values()), shift_z))
    hip = add(hip, (.018 * weight_shift, .009 * breathing, .007 * head_sway))
    chest = add(chest, (.038 * weight_shift + .012 * small_sway, .014 * breathing, .018 * head_sway))
    # 골반을 무릎 쪽으로 낮추고 몸통은 길이를 유지한 채 기울인다.
    chest = add(hip, mul(unit(sub(chest, hip)), SPINE_LENGTH))
    torso_up = unit(sub(chest, hip))
    # 어퍼 피격에는 턱이 들리는 반동을 넣고 좌우 타격의 반응 방향도 유지한다.
    head = add(chest, (hit_sign * recoil * .10, .39 + (.075 if hit_kind == "uppercut" else .015) * recoil,
                       facing * (.015 + .03 * drive - .12 * recoil)))
    head = add(head, (.016 * head_sway, .005 * small_sway, 0))
    shoulders, elbows, hands, feet, knees, ankles, glove_frames = {}, {}, {}, {}, {}, {}, {}
    for hand in ("left", "right"):
        anatomical = -1 if hand == "left" else 1
        screen_sign = anatomical * facing
        style, hand_extension, amount, coil, returning = channels[hand]
        target_y = style.target_y
        target = (OPPONENT_ORIGIN[0] - .035, target_y, OPPONENT_ORIGIN[2] - .15) if player else (
            PLAYER_ORIGIN[0] + .03 + miss, target_y, .13)
        shoulders[hand] = add(chest, torso_frame((screen_sign * .285, .035, 0), chest_yaw, torso_up))
        # 반대 손은 때리는 동안에도 턱 가까이 남겨 가드가 동시에 풀리지 않게 한다.
        protect = max(clamp(float(guarding)), min(1, extension * 5))
        rest = add(chest, rotate_y((screen_sign * (.34 - .11 * protect),
                                    -.025 + .255 * protect, facing * .27), chest_yaw * .35))
        rest = add(rest, (screen_sign * coil * style.coil_x, -coil * style.coil_y, -facing * coil * .04))
        rest = add(rest, (screen_sign * .006 * breathing,
                          .012 * math.sin(now * 3.3 + anatomical * .45) * idle_weight,
                          facing * .006 * small_sway))
        fist = mix(rest, target, amount)
        arc = math.sin(math.pi * amount)
        fist = add(fist, (screen_sign * style.arc_x * arc * (1 - returning),
                          style.arc_y * arc * (1 - returning),
                          facing * arc * (style.arc_z * (1 - returning) + style.return_z * returning)))
        # 복귀는 턱을 향한 짧은 경로로 접는다. 타격 끝에서 두 경로가 만난다.
        fist = mix(fist, rest, .12 * arc * returning)
        hook_bend = style.hook_bend * amount * (1 - .65 * returning * (1 - amount))
        pole = rotate_y((screen_sign * (.30 + .45 * hook_bend), -.9 + .72 * hook_bend,
                         -facing * .12), chest_yaw * .5)
        elbows[hand], hands[hand] = bend_arm(shoulders[hand], fist, pole)
        forward = unit(sub(hands[hand], elbows[hand]))
        right = unit(cross((0, 1, 0) if abs(forward[1]) < .95 else (0, 0, 1), forward))
        up = cross(forward, right)
        roll = anatomical * style.roll * amount
        glove_frames[hand] = (add(mul(right, math.cos(roll)), mul(up, math.sin(roll))),
                              add(mul(up, math.cos(roll)), mul(right, -math.sin(roll))), forward)
        lead = "right" if player else "left"
        pivot = drive if hand != lead else drive * .25
        feet[hand] = add(origin, (screen_sign * .24, .07 + .035 * pivot,
                                 facing * (.22 if hand == lead else -.22)))
        feet[hand] = add(feet[hand], (0, .008 * max(0, anatomical * weight_shift),
                                     .010 * anatomical * small_sway))
        leg_root = add(hip, rotate_y((screen_sign * .14, -.04, 0), hip_yaw))
        ankle = add(feet[hand], (0, ANKLE_RISE, 0))
        knee_pole = rotate_y((screen_sign * .18, -.08, facing), hip_yaw)
        knees[hand], ankles[hand] = bend_limb(leg_root, ankle, knee_pole, UPPER_LEG_LENGTH, LOWER_LEG_LENGTH)
    return FighterPose(hip, chest, head, shoulders, elbows, hands, feet, hip_yaw, chest_yaw, knees, ankles, glove_frames)


def falling_fighter_pose(pose, progress):
    """관절과 글러브 좌표계를 함께 회전시켜 팔다리 길이를 유지하며 뒤로 넘어진다."""
    if progress <= 0:
        return pose
    elbows, hands, frames = {}, {}, {}
    for side, sign in (("left", 1), ("right", -1)):
        resting = add(pose.hip, (sign * .43, .12, -.10))
        target = mix(pose.hands[side], resting, min(1., progress * 2))
        elbows[side], hands[side] = bend_arm(pose.shoulders[side], target, (sign * .45, -.8, -.1))
        forward = unit(sub(hands[side], elbows[side]))
        right = unit(cross((0, 1, 0) if abs(forward[1]) < .95 else (0, 0, 1), forward))
        frames[side] = (right, cross(forward, right), forward)
    pose = replace(pose, elbows=elbows, hands=hands, glove_frames=frames)
    angle = math.radians(86) * progress
    sine, cosine = math.sin(angle), math.cos(angle)
    pivot = tuple((pose.feet["left"][axis] + pose.feet["right"][axis]) / 2 for axis in range(3))

    def rotate(vector):
        x, y, z = vector
        return rotate_y((x, y * cosine - z * sine, y * sine + z * cosine), .55 * progress)

    def transform(point):
        return add(pivot, rotate(sub(point, pivot)))

    joints = {name: {side: transform(point) for side, point in getattr(pose, name).items()}
              for name in ("shoulders", "elbows", "hands", "feet", "knees", "ankles")}
    centers = {name: transform(getattr(pose, name)) for name in ("hip", "chest", "head")}
    lowest = min(point[1] for group in joints.values() for point in group.values())
    floor = min(point[1] for point in pose.feet.values())
    shift = (.25 * progress, max(0., floor - lowest), .10 * progress)
    joints = {name: {side: add(point, shift) for side, point in group.items()} for name, group in joints.items()}
    centers = {name: add(point, shift) for name, point in centers.items()}
    frames = {side: tuple(rotate(axis) for axis in frame) for side, frame in pose.glove_frames.items()}
    return replace(pose, **centers, **joints, glove_frames=frames)


def build_fighter(mesh, pose, *, player, face=None):
    skin = (207, 153, 116) if player else (216, 163, 121)
    trunks = (20, 103, 117) if player else (32, 37, 50)
    shirt = (23, 64, 77) if player else skin
    gloves = (29, 201, 192) if player else (224, 48, 65)
    trim = (239, 207, 133) if player else (211, 66, 77)
    facing = 1 if player else -1
    torso_up = unit(sub(pose.chest, pose.hip))
    for side in ("left", "right"):
        sign = (-1 if side == "left" else 1) * facing
        hip = add(pose.hip, rotate_y((sign * .14, -.04, 0), pose.hip_yaw))
        knee = pose.knees[side]
        ankle = pose.ankles[side]
        mesh.tube(hip, knee, .145, skin, .108)
        mesh.tube(knee, ankle, .10, skin, .065)
        mesh.ellipsoid(knee, (.11, .12, .11), skin, 8, 3)
        mesh.tube(hip, mix(hip, knee, .68), .17, trunks, .16)
        # A narrow side stripe follows the leg through punches and ducking.
        stripe = rotate_y((sign * .162, 0, 0), pose.hip_yaw)
        mesh.tube(add(hip, stripe), add(mix(hip, knee, .65), mul(stripe, .95)),
                  .012, trim, sides=5)
        boot_top = add(pose.feet[side], (0, .17, 0))
        mesh.tube(pose.feet[side], boot_top, .088, (29, 34, 44), .083)
        mesh.ellipsoid(add(pose.feet[side], (0, -.025, facing * .055)), (.095, .07, .18), (25, 31, 42),
                       8, 3, yaw=pose.hip_yaw)
    mesh.torso(pose.hip, pose.chest, .20, .32, .15, shirt, pose.hip_yaw, pose.chest_yaw, torso_up)
    # Sloping traps join the shoulders to the neck instead of leaving a long cylinder.
    mesh.torso(pose.chest, add(pose.head, (0, -.22, 0)), .29, .105, .125, shirt,
               pose.chest_yaw, pose.chest_yaw, torso_up)
    mesh.torso(add(pose.hip, (0, -.13, 0)), add(pose.hip, (0, .025, 0)), .24, .215, .165, trunks,
               pose.hip_yaw, pose.hip_yaw)
    mesh.torso(add(pose.hip, (0, .015, 0)), add(pose.hip, (0, .075, 0)), .22, .22, .169,
               trim, pose.hip_yaw, pose.hip_yaw)
    if player:
        # 단색 등판과 어깨 띠가 앞을 보는 상대와 플레이어의 뒷모습을 구분한다.
        for sign in (-1, 1):
            mesh.face((add(pose.chest, torso_frame((sign * .23 - .035, 0, -.152), pose.chest_yaw, torso_up)),
                       add(pose.chest, torso_frame((sign * .23 + .035, 0, -.152), pose.chest_yaw, torso_up)),
                       add(pose.hip, rotate_y((sign * .14 + .025, .08, -.153), pose.hip_yaw)),
                       add(pose.hip, rotate_y((sign * .14 - .025, .08, -.153), pose.hip_yaw))), (55, 159, 166))
        # Small shield on the upper back, built in the same torso frame as the shirt.
        mesh.face([add(pose.chest, torso_frame(p, pose.chest_yaw, torso_up)) for p in
                   ((-.045, -.08, -.154), (.045, -.08, -.154), (.035, -.16, -.158),
                    (0, -.19, -.158), (-.035, -.16, -.158))], trim)
    else:
        for sign in (-1, 1):
            mesh.tube(add(pose.chest, torso_frame((sign * .035, -.06, -.155), pose.chest_yaw, torso_up)),
                      add(pose.chest, torso_frame((sign * .22, -.035, -.13), pose.chest_yaw, torso_up)),
                      .009, (164, 113, 83), sides=5)
    mesh.tube(add(pose.chest, (0, .035, 0)), add(pose.head, (0, -.12, 0)), .09, skin)
    if face is not None:
        if not face.attempted:
            face._load()
        if face.image is not None:
            height = .43
            mesh.images.append((face.image, add(pose.head, (0, .015, -.16)),
                                height * face.image.get_width() / face.image.get_height(), height))
        else:
            face = None
    if player or face is None:
        mesh.ellipsoid(pose.head, (.15, .205, .155), skin)
        mesh.ellipsoid(add(pose.head, (0, .105, -.008 if player else .025)), (.158, .125, .158),
                       (26, 29, 36) if player else (50, 37, 30), 12, 5)
        if not player:
            x, y, z = pose.head
            for sign in (-1, 1):
                mesh.tube((x + sign * .04, y + .005, z - .15),
                          (x + sign * .095, y + .014, z - .14), .009, (38, 31, 30), sides=5)
            mesh.ellipsoid((x, y - .045, z - .15), (.026, .035, .039), skin, 6, 3)
            mesh.tube((x - .04, y - .105, z - .123), (x + .04, y - .105, z - .123),
                      .008, (93, 56, 47), sides=5)
    for side in ("left", "right"):
        shoulder, elbow, hand = pose.shoulders[side], pose.elbows[side], pose.hands[side]
        mesh.ellipsoid(shoulder, (.115, .13, .115), skin, 10, 5)
        mesh.tube(shoulder, elbow, .10, skin, .085)
        mesh.tube(elbow, hand, .084, skin, .062)
        cuff = mix(elbow, hand, .80)
        mesh.tube(cuff, mix(elbow, hand, .97), .089, (231, 234, 220), .09)
        mesh.tube(mix(elbow, hand, .89), mix(elbow, hand, .95), .092, trunks, .093)
        frame = pose.glove_frames[side]
        mesh.ellipsoid(hand, (.135, .14, .17), gloves, 14, 7, basis=frame)
        patch = add(hand, mul(frame[2], .162))
        mesh.ellipsoid(patch, (.052, .035, .009), (235, 234, 214), 8, 3, basis=frame)
        thumb = add(hand, add(mul(frame[0], .095 if side == "left" else -.095), mul(frame[1], -.065)))
        mesh.ellipsoid(thumb, (.065, .08, .075), gloves, 7, 3, basis=frame)


def build_ring():
    mesh = Mesh()
    # A restrained center seal and canvas seams keep the floor from looking empty.
    for radius in (1.18, 1.23):
        for i in range(80):
            a, b = i * math.tau / 80, (i + 1) * math.tau / 80
            mesh.face(((radius * math.cos(a), -.025, .6 + radius * math.sin(a)),
                       (radius * math.cos(b), -.025, .6 + radius * math.sin(b)),
                       ((radius + .012) * math.cos(b), -.025, .6 + (radius + .012) * math.sin(b)),
                       ((radius + .012) * math.cos(a), -.025, .6 + (radius + .012) * math.sin(a))),
                      (119, 145, 155), lit=False)
    for x in (-3.7, 3.7):
        mesh.face(((x - .055, -.026, -1.3), (x + .055, -.026, -1.3),
                   (x + .055, -.026, 4.7), (x - .055, -.026, 4.7)), (160, 173, 173), lit=False)
    ring = [(-3.7, 0, -1.3), (-3.7, 0, 4.7), (3.7, 0, 4.7), (3.7, 0, -1.3)]
    for i, (x, _, z) in enumerate(ring):
        mesh.tube((x, 0, z), (x, 1.85, z), .065, (111, 131, 150), sides=8)
        mesh.tube((x, .60, z), (x, 1.70, z), .15, (174, 36, 57) if i < 2 else (27, 99, 154), sides=8)
        for band in (.68, 1.08, 1.52):
            mesh.tube((x, band, z), (x, band + .045, z), .153, (203, 200, 183), sides=8)
    for height, color in ((.55, (37, 102, 154)), (.93, (203, 211, 208)), (1.31, (186, 46, 64)),
                          (1.65, (214, 218, 209))):
        for a, b in zip(ring, ring[1:]):
            mesh.tube((a[0], height, a[2]), (b[0], height, b[2]), .024, color, sides=5)
    # 관객 배치를 고정해 프레임마다 위치가 바뀌지 않게 한다.
    palette = ((27, 38, 56), (52, 31, 47), (28, 47, 55), (51, 44, 39), (38, 34, 55))
    for row in range(4):
        z, base_y = 5.5 + row * .85, .60 + row * .41
        mesh.face(((-9, base_y - .36, z - .25), (9, base_y - .36, z - .25),
                   (9, base_y - .36, z + .6), (-9, base_y - .36, z + .6)), (16, 25, 40), lit=False)
        for i in range(31):
            x = -8.7 + i * .58 + row * .12
            base = base_y + .035 * math.sin(i * 3.7 + row)
            mesh.torso((x, base - .30, z), (x, base + .02, z), .12, .15, .09,
                       palette[(i * 3 + row) % len(palette)])
            mesh.ellipsoid((x, base + .15, z), (.075, .105, .075),
                           (71 + i % 3 * 9, 63 + i % 4 * 5, 63 + i % 3 * 6), 6, 3)
    return mesh


def draw_canvas(background, camera):
    """Perspective-project a procedural fabric canvas; no external artwork is needed."""
    if not pygame.font.get_init():
        pygame.font.init()
    edge = 768
    yy, xx = np.mgrid[0:edge, 0:edge]
    world_x, world_z = xx / (edge - 1) * 10 - 5, 6 - yy / (edge - 1) * 8
    light = np.exp(-((world_x + .2) ** 2 / 10 + (world_z - .8) ** 2 / 8))
    grain = np.random.default_rng(7).normal(0, .65, (edge, edge))
    weave = (xx % 3 == 0) * .7 + (yy % 3 == 0) * .7
    pixels = np.stack([a + b * light + grain + weave for a, b in ((38, 43), (55, 53), (74, 57))], axis=-1)
    texture = pygame.surfarray.make_surface(np.clip(pixels, 0, 255).astype(np.uint8).swapaxes(0, 1))
    for x in (100, 668):
        pygame.draw.line(texture, (70, 89, 105), (x, 0), (x, edge), 1)
    for y in (130, 430, 730):
        pygame.draw.line(texture, (70, 89, 105), (0, y), (edge, y), 1)
    for title, size, y, color in (("SHADOW", 76, 400, (107, 133, 143)),
                                 ("F I G H T E R", 31, 452, (103, 127, 138)),
                                 ("S O U T H P A W   A R E N A", 18, 125, (87, 109, 127))):
        font = pygame.font.Font(pygame.font.match_font("bahnschrift", bold=True), size)
        text = font.render(title, True, color)
        texture.blit(text, text.get_rect(center=(edge // 2, y)))
    source = np.float32(((0, 0), (edge - 1, 0), (edge - 1, edge - 1), (0, edge - 1)))
    corners = [camera.project(point) for point in ((-5, -.03, 6), (5, -.03, 6),
                                                  (5, -.03, -2), (-5, -.03, -2))]
    if any(point is None for point in corners):
        return
    transform = cv2.getPerspectiveTransform(source, np.float32([p[:2] for p in corners]))
    pixels = pygame.surfarray.array3d(texture).swapaxes(0, 1)
    warped = cv2.warpPerspective(pixels, transform, background.get_size(), flags=cv2.INTER_LINEAR)
    mask = cv2.warpPerspective(np.full((edge, edge), 255, np.uint8), transform, background.get_size())
    floor = pygame.Surface(background.get_size(), pygame.SRCALPHA)
    pygame.surfarray.blit_array(floor, warped.swapaxes(0, 1))
    pygame.surfarray.pixels_alpha(floor)[:] = mask.T
    background.blit(floor, (0, 0))


def arena_background(size, camera, ring):
    """Cache the arena lighting and finishing layers instead of drawing them each frame."""
    width, height = size
    background = pygame.Surface(size)
    for y in range(height):
        t = y / height
        pygame.draw.line(background, (round(6 + 12 * t), round(11 + 14 * t), round(23 + 19 * t)),
                         (0, y), (width, y))
    draw_canvas(background, camera)
    ring.paint(background, camera)
    atmosphere = pygame.Surface((width // 4, height // 4), pygame.SRCALPHA)
    w, h = atmosphere.get_size()
    for source, target, color in ((.14, .48, (101, 167, 219)), (.86, .53, (246, 200, 134))):
        pygame.draw.polygon(atmosphere, (*color, 12),
                            ((round(source * w), 12), (round((target - .3) * w), h),
                             (round((target + .3) * w), h)))
    background.blit(pygame.transform.smoothscale(atmosphere, size), (0, 0))
    # Truss, luminous fixtures and rows of small aisle lights establish arena scale.
    for fraction in (.09, .28, .72, .91):
        x, y = round(width * fraction), round(height * .165)
        pygame.draw.line(background, (51, 66, 85), (x - 26, y - 16), (x + 28, y + 1), 4)
        glow = pygame.Surface((100, 70), pygame.SRCALPHA)
        for radius in range(34, 1, -2):
            pygame.draw.circle(glow, (245, 217, 167, round(60 * (1 - radius / 35) ** 2)),
                               (50, 35), radius)
        background.blit(glow, (x - 50, y - 35))
        pygame.draw.ellipse(background, (255, 239, 206), (x - 10, y - 3, 20, 5))
    for i in range(28):
        x = round((i + .5) * width / 28)
        pygame.draw.line(background, (43, 81, 108), (x, round(height * .46)),
                         (x + 9, round(height * .46)), 2)
    # A low-resolution vignette is smoothly enlarged once and reused.
    vignette = pygame.Surface((110, 70), pygame.SRCALPHA)
    for y in range(70):
        for x in range(110):
            distance = ((x - 57) / 64) ** 2 + ((y - 32) / 48) ** 2
            vignette.set_at((x, y), (2, 7, 17, round(min(100, max(0, distance - .22) * 57))))
    return background, pygame.transform.smoothscale(vignette, size)


@lru_cache(maxsize=16)
def impact_sprite(frame):
    age = frame / 60
    layer = pygame.Surface((180, 180), pygame.SRCALPHA)
    fade = max(0, 1 - age / .22)
    radius = 9 + age * 210
    for size, alpha in ((34, 16), (23, 26), (12, 65)):
        pygame.draw.circle(layer, (255, 195, 101, round(alpha * fade)), (90, 90), size)
    pygame.draw.circle(layer, (255, 227, 173, round(180 * fade)), (90, 90), round(radius), 2)
    for i in range(12):
        angle = i * math.tau / 12 + .18
        distance = radius * (1 + .20 * math.sin(i * 8.1))
        length = (9 + i % 3 * 5) * fade
        start = (90 + math.cos(angle) * distance, 90 + math.sin(angle) * distance + age * age * 160)
        end = (start[0] + math.cos(angle) * length, start[1] + math.sin(angle) * length)
        pygame.draw.line(layer, (255, 225, 164, round(255 * fade)), start, end, 2)
    if frame < 4:
        pygame.draw.circle(layer, (255, 249, 223, round(220 * fade)), (90, 90), max(2, 8 - frame * 2))
    return layer


class ArenaMotion:
    """표시 자세만 완화한다. 검출 상태와 상대의 실제 공격 도착 시각에는 관여하지 않는다."""

    def __init__(self):
        self.at = None
        self.extension = self.lateral = self.duck = self.guard = 0.0
        self.side, self.kind = "right", "straight"
        self.recovering = False

    def update(self, now, side, kind, extension, lateral, duck, *, guarding=False):
        dt = 1 / 60 if self.at is None else max(0, min(.1, now - self.at))
        self.at = now
        if side != self.side and extension > .03:
            self.extension = 0
        if extension > .03:
            self.side, self.kind = side, kind
        self.recovering = extension < self.extension - .001
        tau = .065 if self.recovering else .023
        self.extension += (extension - self.extension) * (1 - math.exp(-dt / tau))
        if self.extension < .002 and extension == 0:
            self.extension = 0
        alpha = 1 - math.exp(-dt / .055)
        self.lateral += (lateral - self.lateral) * alpha
        self.duck += (duck - self.duck) * alpha
        self.guard += (float(guarding) - self.guard) * alpha


class ArenaScene:
    def __init__(self):
        self.ring = build_ring()
        self.camera = None
        self.background = None
        self.vignette = self.shadows = None
        self.motion = ArenaMotion()
        self.animation = None
        self.last_opponent = self.ko_initial_pose = None

    def draw(self, surface, animation, now, arms, dodge, guard, defense, evade_offset=(0, 0)):
        if self.animation is not animation:
            self.motion = ArenaMotion()
            self.animation = animation
            self.last_opponent = self.ko_initial_pose = None
        if self.camera is None or self.camera.size != surface.get_size():
            self.camera = ArenaCamera(surface.get_size())
            self.background, self.vignette = arena_background(surface.get_size(), self.camera, self.ring)
            self.shadows = pygame.Surface(surface.get_size(), pygame.SRCALPHA)
        impact = animation.player_impact(now)
        shake_x, shake_y = animation.attack_shake(now)
        self.camera.shake = (impact.x * .5 + shake_x, impact.y * .5 + shake_y)
        surface.fill((11, 19, 29))
        surface.blit(self.background, (round(self.camera.shake[0]), round(self.camera.shake[1])))
        draw_special_background(surface, animation, now, surface.get_rect(),
                                self.camera.project(add(OPPONENT_ORIGIN, (0, 1.7, 0)))[:2])
        mesh = Mesh(cull=True, viewpoint=self.camera.eye)
        punches = {side: animation.player_punch(side, status, now) for side, status in arms.items()}
        evasion = animation.evasion_pose(dodge, now)
        self.motion.update(now, "right", "straight", 0, 0, 0,
                           guarding=not animation.player_downed and not animation.knockout.active(now))
        player = fighter_pose(player=True, now=now, punches=punches,
                              guarding=self.motion.guard, lateral=evasion.lateral,
                              duck=evasion.duck, recoil=impact.flash / 104,
                              hit_side=animation.received_side, hit_kind=defense.attack_kind)
        attack = opponent_pose(defense, now)
        age = now - animation.last_hit
        recoil = animation.opponent_recoil(now)
        special_recoil = animation.special_impact_strength(now)
        opponent = fighter_pose(player=False, now=now, extension=attack.extension, side=attack.side,
                                kind=attack.kind, preparation=attack.preparation, recoil=recoil,
                                lateral=evade_offset[0] / 170 + (-1 if animation.side == "right" else 1) * special_recoil * .10,
                                duck=max(0, evade_offset[1] / 170),
                                miss=attack.miss_offset / 140, recovering=defense.phase in ("RESULT", "OVER"),
                                hit_side=animation.side, hit_kind=animation.kind,
                                idle=0 if defense.phase == "OVER" else 1)
        if animation.knockout.active(now):
            if self.ko_initial_pose is None:
                self.ko_initial_pose = self.last_opponent or opponent
            opponent = falling_fighter_pose(self.ko_initial_pose, animation.knockout.sample(now).fall)
        else:
            self.last_opponent = opponent
            self.ko_initial_pose = None
        self.shadows.fill((0, 0, 0, 0))
        for pose, width in ((player, .56), (opponent, .47)):
            center = mix(pose.feet["left"], pose.feet["right"], .5)
            for ring in range(9, 0, -1):
                scale = .35 + ring * .10
                points = [self.camera.project((center[0] + width * scale * math.cos(i * math.tau / 28),
                                               -.018, center[2] + .30 * scale * math.sin(i * math.tau / 28)))
                          for i in range(28)]
                if all(point is not None for point in points):
                    pygame.draw.polygon(self.shadows, (3, 9, 17, 108 - ring * 9),
                                        [(p[0], p[1]) for p in points])
        surface.blit(self.shadows, (0, 0))
        build_fighter(mesh, player, player=True)
        build_fighter(mesh, opponent, player=False, face=animation.face)
        mesh.paint(surface, self.camera)
        surface.blit(self.vignette, (0, 0))
        if animation.knockout.active(now):
            head = self.camera.project(opponent.head)
            draw_dizzy_stars(surface, (head[0], head[1] - 38), now - animation.knockout.started_at,
                            animation.knockout.sample(now).stars)
        draw_special_contact(surface, animation, now, surface.get_rect(), self.camera.project(opponent.head)[:2])
        if 0 <= age < .22:
            at = self.camera.project(opponent.head)
            surface.blit(impact_sprite(round(age * 60)), (round(at[0]) - 90, round(at[1]) - 90))
        strength = animation.evasion_strength(now)
        if impact.flash or strength:
            overlay = pygame.Surface(surface.get_size(), pygame.SRCALPHA)
            if impact.flash:
                overlay.fill((220, 30, 44, impact.flash // 3))
                color = (255, 65, 80, min(255, impact.flash * 2))
            else:
                color = (68, 235, 219, round(170 * strength))
            pygame.draw.rect(overlay, color, overlay.get_rect(), 5)
            surface.blit(overlay, (0, 0))
        return player, opponent
