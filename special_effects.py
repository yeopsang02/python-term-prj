"""필살기 배경·컷인·접촉 효과. 타격 판정과 입력 화면에는 관여하지 않는다."""

import math

import pygame

from special_move import SPECIAL_INTRO_SECONDS


def effect_strength(animation, now):
    if animation.special_active and animation.special_started_at is not None:
        return max(0., min(1., (now - animation.special_started_at) / .12))
    return animation.special_impact_strength(now)


def draw_special_background(screen, animation, now, rect, target):
    strength = effect_strength(animation, now)
    if not strength:
        return
    rect = pygame.Rect(rect)
    layer = pygame.Surface(rect.size, pygame.SRCALPHA)
    layer.fill((6, 3, 24, round(175 * strength)))
    cx, cy = target[0] - rect.x, target[1] - rect.y
    age = now - animation.special_started_at
    reach = math.hypot(rect.width, rect.height)
    for index in range(42):
        angle = index * math.tau / 42 + .045 * math.sin(age * 1.6)
        radius = 100 + (index * 37 + age * 145) % 210
        start = (cx + math.cos(angle) * radius, cy + math.sin(angle) * radius)
        end = (cx + math.cos(angle) * reach, cy + math.sin(angle) * reach)
        color = (106, 66, 245, round(105 * strength)) if index % 3 else (65, 236, 242, round(155 * strength))
        pygame.draw.line(layer, color, start, end, 1 + int(index % 5 == 0) * 2)
    for index in range(3):
        radius = 95 + (age * 120 + index * 88) % 265
        pygame.draw.ellipse(layer, (88, 210, 247, round(48 * strength)),
                            (cx - radius, cy - radius * .55, radius * 2, radius * 1.1), 2)
    pygame.draw.rect(layer, (119, 84, 244, round(155 * strength)), layer.get_rect(), 3)
    screen.blit(layer, rect)


def draw_special_contact(screen, animation, now, rect, target):
    if animation.special_impact_at is None:
        return
    age = now - animation.special_impact_at
    if not 0 <= age < .55:
        return
    rect = pygame.Rect(rect)
    layer = pygame.Surface(rect.size, pygame.SRCALPHA)
    cx, cy = round(target[0] - rect.x), round(target[1] - rect.y)
    final = animation.special_impact_step == 2
    scale = 1.45 if final else 1.
    fade = (1 - age / .55) ** 2
    if age < .09:
        layer.fill((255, 229, 170, round((65 if final else 36) * (1 - age / .09))))
    radius = round((16 + 210 * age) * scale)
    pygame.draw.circle(layer, (255, 220, 117, round(240 * fade)), (cx, cy), radius, max(1, round(5 * fade)))
    pygame.draw.circle(layer, (107, 251, 244, round(175 * fade)), (cx, cy), radius + 13, 2)
    for index in range(16):
        angle = index * math.tau / 16 + .12
        inner, outer = (18 + age * 145) * scale, (48 + (index % 3) * 14 + age * 245) * scale
        pygame.draw.line(layer, (255, 241, 194, round(255 * fade)),
                         (cx + math.cos(angle) * inner, cy + math.sin(angle) * inner),
                         (cx + math.cos(angle) * outer, cy + math.sin(angle) * outer), max(1, round(4 * fade)))
    if age < .16:
        points = []
        for index in range(16):
            radius = (34 if index % 2 == 0 else 8) * scale * (1 - age / .23)
            angle = index * math.tau / 16
            points.append((cx + math.cos(angle) * radius, cy + math.sin(angle) * radius))
        pygame.draw.polygon(layer, (255, 253, 230, round(230 * (1 - age / .16))), points)
    screen.blit(layer, rect)


def draw_special_overlay(screen, animation, now, fonts, rect):
    if animation.special_interrupted_at is not None and 0 <= now - animation.special_interrupted_at < .8:
        rect = pygame.Rect(rect)
        label = fonts[1].render("상대 회피! 필살기 중단", True, (255, 219, 126))
        plate = pygame.Surface((label.get_width() + 28, label.get_height() + 16), pygame.SRCALPHA)
        plate.fill((9, 12, 31, 230))
        plate.blit(label, (14, 8))
        position = (plate.get_rect(midbottom=(rect.centerx, rect.bottom - 14)) if rect.height < 400 else
                    plate.get_rect(midtop=(rect.centerx, rect.top + 24)))
        screen.blit(plate, position)
        return
    strength = effect_strength(animation, now)
    if not strength:
        return
    rect = pygame.Rect(rect)
    layer = pygame.Surface(rect.size, pygame.SRCALPHA)
    age = now - animation.special_started_at
    intro = animation.special_active and 0 <= age < SPECIAL_INTRO_SECONDS
    bar = round((22 if intro else 13) * strength)
    pygame.draw.rect(layer, (3, 5, 16, 230), (0, 0, rect.width, bar))
    pygame.draw.rect(layer, (3, 5, 16, 230), (0, rect.height - bar, rect.width, bar))
    if intro:
        fade = min(1., age / .10, (SPECIAL_INTRO_SECONDS - age) / .16)
        center_y = rect.height // 2
        slide = round(90 * max(0., 1 - age / .18) ** 2)
        pygame.draw.polygon(layer, (11, 13, 38, round(235 * fade)),
                            [(0, center_y - 62), (rect.width, center_y - 84),
                             (rect.width, center_y + 62), (0, center_y + 84)])
        pygame.draw.line(layer, (255, 216, 116, round(255 * fade)),
                         (0, center_y - 62), (rect.width, center_y - 84), 3)
        pygame.draw.line(layer, (91, 239, 246, round(255 * fade)),
                         (0, center_y + 84), (rect.width, center_y + 62), 3)
        title = fonts[3].render("필살기 작동!!!", True, (255, 234, 167))
        zoom = 1 + .13 * max(0., 1 - age / .24)
        title = pygame.transform.smoothscale(title, (round(title.get_width() * zoom), round(title.get_height() * zoom)))
        title.set_alpha(round(255 * fade))
        x = (rect.width - title.get_width()) // 2 - slide
        y = center_y - title.get_height() // 2 - 8
        shadow = title.copy()
        shadow.fill((34, 14, 68, 255), special_flags=pygame.BLEND_RGBA_MULT)
        layer.blit(shadow, (x + 4, y + 5))
        layer.blit(title, (x, y))
        subtitle = fonts[2].render("LEFT UPPER  /  RIGHT HOOK  /  LEFT CROSS", True, (119, 241, 247))
        subtitle.set_alpha(round(255 * fade))
        layer.blit(subtitle, ((rect.width - subtitle.get_width()) // 2, center_y + 39))
    elif animation.special_active:
        label = fonts[1].render(f"SLOW MOTION  /  {animation.special_step + 1} OF 3", True, (255, 229, 156))
        plate = label.get_rect(center=(rect.width // 2, 43)).inflate(28, 12)
        pygame.draw.rect(layer, (9, 12, 31, 225), plate, border_radius=5)
        layer.blit(label, label.get_rect(center=plate.center))
    screen.blit(layer, rect)
