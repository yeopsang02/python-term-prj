r"""어깨 너머 3인칭 복서 대련. 실행: .\.venv\Scripts\python.exe .\play_sandbag.py"""

import argparse
from array import array
from dataclasses import asdict
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import queue
import random
import sys
import time

import check_punches as tracking
from pygame._sdl2.video import Window
from sandbag_session import COUNTER_DAMAGE, COUNTER_SECONDS, OPPONENT_MAX_HP, KeyboardInput, SandbagSession
from dodge_detector import DodgeDetector
from guard_detector import GuardStatus
from defense_practice import DefensePractice, OPPONENT_ATTACKS, defense_sample
from punch_delivery import PunchDelivery, dispatch_punch
from boxing_scene import BoxingAnimation, EVASION_SLOW_SECONDS, draw_boxing_scene
from game_audio import BackgroundMusic, make_special_sounds
from match_round import MatchRound
from opponent_evasion import OpponentEvasion
from arena_scene import ArenaScene
from special_move import REQUIRED_EVADES, left_v_sign
from special_effects import draw_special_overlay
from player_revival import DOWN_COUNT_SECONDS, RUB_SECONDS, prayer_observation

pygame, base = tracking.pygame, tracking.base
BG, PANEL, INK = (12, 18, 29), (22, 32, 48), (235, 241, 249)
MUTED, CYAN, PINK = (137, 157, 179), (68, 222, 219), (255, 113, 148)
GOLD = (255, 219, 126)
SIDE_COLORS = {"left": CYAN, "right": PINK}
OPPONENT_LABELS = {"jab": "잽", "cross": "스트레이트", "hook": "훅", "uppercut": "어퍼"}
SELF_TEST_ORDER = (OPPONENT_ATTACKS[0], OPPONENT_ATTACKS[1], OPPONENT_ATTACKS[2], OPPONENT_ATTACKS[5])
GAME_SIZE = (1100, 700)
TRACKING_WIDTH = 420
CANVAS_SIZE = (GAME_SIZE[0] + TRACKING_WIDTH, GAME_SIZE[1])


@lru_cache(maxsize=32)
def panel_tile(size, accent=None):
    """Shared cached HUD finish, including translucent fill and a fine illuminated edge."""
    tile = pygame.Surface(size, pygame.SRCALPHA)
    pygame.draw.rect(tile, (8, 17, 29, 237), tile.get_rect(), border_radius=12)
    pygame.draw.rect(tile, (66, 85, 105, 165), tile.get_rect(), 1, border_radius=12)
    pygame.draw.line(tile, (125, 149, 168, 65), (14, 1), (size[0] - 14, 1))
    if accent:
        pygame.draw.rect(tile, (*accent, 230), (0, 15, 3, size[1] - 30), border_radius=2)
    return tile


def draw_panel(screen, rect, accent=None):
    screen.blit(panel_tile((rect.width, rect.height), accent), rect)


def draw_vitality(screen, rect, hp, color, *, reverse=False):
    pygame.draw.rect(screen, (30, 43, 57), rect, border_radius=4)
    inner = rect.inflate(-4, -4)
    width = round(inner.width * max(0, min(1, hp / 100)))
    if width:
        fill = pygame.Rect(inner.right - width if reverse else inner.x, inner.y, width, inner.height)
        for y in range(fill.height):
            brightness = 1.13 - .31 * y / max(1, fill.height - 1)
            shade = tuple(min(255, round(channel * brightness)) for channel in color)
            pygame.draw.line(screen, shade, (fill.x, fill.y + y), (fill.right - 1, fill.y + y))
        pygame.draw.line(screen, (227, 247, 239), (fill.x, fill.y), (fill.right - 1, fill.y))
    for tick in range(1, 10):
        x = inner.x + round(inner.width * tick / 10)
        pygame.draw.line(screen, (9, 19, 29), (x, inner.y + 2), (x, inner.bottom - 1))
    pygame.draw.rect(screen, (75, 96, 112), rect, 1, border_radius=4)


class GameDisplay:
    """기존 배치를 화면 크기에 맞춰 비율을 유지하며 확대한다."""

    def __init__(self, *, headless=False):
        desktop = pygame.display.get_desktop_sizes()[0]
        scale = min(1600 / CANVAS_SIZE[0], desktop[0] * .92 / CANVAS_SIZE[0],
                    desktop[1] * .88 / CANVAS_SIZE[1])
        self.windowed_size = (CANVAS_SIZE if headless else
                              tuple(max(1, round(value * scale)) for value in CANVAS_SIZE))
        self.fullscreen = False
        self.window = pygame.display.set_mode(self.windowed_size, pygame.RESIZABLE)
        self.native_window = Window.from_display_module()
        self.windowed_position = self.native_window.position
        self.canvas = pygame.Surface(CANVAS_SIZE).convert()
        self.scaled = None

    def toggle_fullscreen(self):
        if self.fullscreen:
            self.native_window.borderless = False
            self.native_window.size = self.windowed_size
            self.native_window.position = self.windowed_position
        else:
            self.windowed_size = self.window.get_size()
            self.windowed_position = self.native_window.position
            # 해상도를 바꾸지 않는 테두리 없는 전체화면으로 디스플레이 호환성을 유지한다.
            self.native_window.borderless = True
            self.native_window.position = (0, 0)
            self.native_window.size = pygame.display.get_desktop_sizes()[0]
        pygame.event.pump()
        self.window = pygame.display.get_surface()
        self.fullscreen = not self.fullscreen

    def present(self):
        width, height = self.window.get_size()
        scale = min(width / CANVAS_SIZE[0], height / CANVAS_SIZE[1])
        size = (max(1, round(CANVAS_SIZE[0] * scale)),
                max(1, round(CANVAS_SIZE[1] * scale)))
        if self.scaled is None or self.scaled.get_size() != size:
            self.scaled = pygame.Surface(size).convert()
        pygame.transform.smoothscale(self.canvas, size, self.scaled)
        self.window.fill(BG)
        self.window.blit(self.scaled, ((width - size[0]) // 2, (height - size[1]) // 2))
        pygame.display.flip()


def make_sounds(mute):
    if mute:
        return None, None
    try:
        pygame.mixer.init(frequency=22050, size=-16, channels=1, buffer=512)
        rng = random.Random(7)
        sounds = []
        for frequency, volume, decay, length in ((105, 6500, 32, 3000), (64, 9400, 24, 4800)):
            samples = array("h", (int(volume * math.exp(-decay * index / 22050) * (
                .65 * math.sin(math.tau * frequency * index / 22050) + .35 * rng.uniform(-1, 1)))
                for index in range(length)))
            sounds.append(pygame.mixer.Sound(buffer=samples))
        return tuple(sounds)
    except pygame.error:
        return None, None  # 출력 장치가 없어도 게임은 실행한다.


def card(screen, rect, title, value, fonts, color=INK):
    draw_panel(screen, rect)
    base.text(screen, fonts[2], title, (rect.x + 16, rect.y + 11), MUTED)
    base.text(screen, fonts[0], str(value), (rect.x + 16, rect.y + 32), color)


def draw_match_result(screen, fonts, result, session, defense):
    shade = pygame.Surface(screen.get_size(), pygame.SRCALPHA)
    shade.fill((4, 9, 18, 192))
    screen.blit(shade, (0, 0))
    panel = pygame.Rect(286, 174, 528, 354)
    pygame.draw.rect(screen, PANEL, panel, border_radius=18)
    accent = CYAN if result.outcome == "won" else PINK if result.outcome == "lost" else INK
    pygame.draw.rect(screen, accent, panel, width=2, border_radius=18)

    def center_text(text, font, y, color):
        base.text(screen, font, text, (panel.centerx - font.size(text)[0] // 2, y), color)

    center_text("경기 결과", fonts[2], 199, MUTED)
    center_text({"won": "승리", "lost": "패배", "draw": "무승부"}[result.outcome], fonts[3], 224, accent)
    center_text("KO" if result.reason == "ko" else "시간 종료 · 남은 체력으로 판정", fonts[1], 286, INK)
    card(screen, pygame.Rect(314, 326, 226, 80), "내 체력", f"{result.player_hp} / 100", fonts, CYAN)
    card(screen, pygame.Rect(560, 326, 226, 80), "상대 체력", f"{result.opponent_hp} / {OPPONENT_MAX_HP}", fonts, PINK)
    center_text(f"타격 {session.total}   회피 {defense.evades}   막기 {defense.blocks}   피격 {defense.hits}",
                fonts[2], 430, INK)
    center_text("R  다시 시작     ·     ESC  종료", fonts[2], 484, MUTED)


def draw_defense_cue(screen, now, fonts, guard, defense, match, ready, calibrating=False, evade_phase=None):
    pygame.draw.rect(screen, BG, (44, 174, 610, 51), border_radius=9)
    message, color = defense_cue_message(guard, defense, match, ready, calibrating, evade_phase)
    base.text(screen, fonts[1], message, (61, 186), color)
    if defense.phase == "WINDUP":
        progress = max(0, min(1, 1 - (defense.impact_at - now) / defense.attack_windup))
        pygame.draw.rect(screen, PINK, (46, 221, round(606 * progress), 3))


def defense_cue_message(guard, defense, match, ready, calibrating=False, evade_phase=None):
    color = CYAN
    if not match.started and calibrating:
        message = "훅·어퍼 보정 중 · 오른쪽 안내를 따라주세요"
    elif not match.started:
        message = "SPACE: 시작 · 가드하거나 좌우로 피하세요" if ready else "가드에서 머리 보정 후 1·2키로 양손 보정"
    elif match.result:
        message = "KO · 경기 종료" if match.result.reason == "ko" else "경기 종료"
        color = PINK if match.result.outcome == "lost" else CYAN
    elif match.paused:
        message = "부활 준비 · 경기 시간 정지"
    elif defense.phase == "WINDUP":
        attack = OPPONENT_LABELS[defense.attack_kind]
        direction = "← 왼쪽" if defense.required_evade_side == "left" else "오른쪽 →"
        evasion = "위빙" if defense.needs_weave else "더킹"
        message, color = f"상대 {attack}! {direction} {evasion} / 가드", PINK
    elif defense.phase == "RESULT" and defense.last_result:
        result = defense.last_result
        message = ("추적 불확실 · 피해 집계 없음" if result.untracked else
                   "WEAVED!  피해 0" if result.evaded and result.weaving else
                   "DODGED!  피해 0" if result.evaded else
                   "BLOCKED!  피해 0" if result.blocked else
                   "HIT! 위빙 필요 · 피해 10" if result.wrong_evasion else
                   "WRONG WAY! 반대 방향 · 피해 10" if result.wrong_direction else "HIT!  피해 10")
        color = CYAN if result.damage == 0 else PINK
    elif evade_phase == "tell":
        message, color = "상대 회피 준비", GOLD
    elif evade_phase == "dodge":
        message, color = "상대 회피 중", GOLD
    elif not guard.tracked:
        message = "머리와 양쪽 어깨를 화면에 보여주세요"
    elif not defense.armed:
        message = "SPACE로 시작하세요"
    else:
        message = "다음 공격을 가드 또는 회피로 대응하세요"
    return message, color


def draw_stage(screen, animation, now, fonts, dodge, guard, defense, match, ready, arms, session,
               opponent_evasion, calibrating=False):
    stage = pygame.Rect(24, 120, 650, 508)
    pygame.draw.rect(screen, PANEL, stage, border_radius=18)
    if match.running and session.counter_open(now):
        base.text(screen, fonts[1], f"반격 +{COUNTER_DAMAGE}", (44, 136), GOLD)
        remaining = 1 - (now - session.counter_at) / COUNTER_SECONDS
        pygame.draw.rect(screen, GOLD, (44, 162, round(118 * remaining), 3))
    else:
        base.text(screen, fonts[1], "1인칭 대련", (44, 139), INK)
    seconds_left = math.ceil(match.remaining(now))
    timer = f"{seconds_left // 60:02d}:{seconds_left % 60:02d}"
    pygame.draw.rect(screen, BG, (190, 133, 82, 33), border_radius=7)
    base.text(screen, fonts[1], timer, (231 - fonts[1].size(timer)[0] // 2, 138),
              PINK if seconds_left <= 10 else INK)
    pygame.draw.rect(screen, BG, (284, 133, 370, 33), border_radius=7)
    base.text(screen, fonts[2], f"상대 HP  {session.opponent_hp} / {OPPONENT_MAX_HP}", (296, 136), INK)
    pygame.draw.rect(screen, (52, 37, 55), (296, 157, 346, 5), border_radius=2)
    hp_width = round(346 * session.opponent_hp / OPPONENT_MAX_HP)
    if hp_width:
        pygame.draw.rect(screen, PINK, (296, 157, hp_width, 5), border_radius=2)
    draw_boxing_scene(screen, animation, now, arms, dodge, guard, defense, opponent_evasion.offset(now))
    age = now - animation.last_hit
    if animation.opponent_evaded_at > animation.last_hit and 0 <= now - animation.opponent_evaded_at < .5:
        base.text(screen, fonts[3], "상대 회피!", (54, 260), GOLD)
    elif 0 <= age < .65:
        label = ("JAB!" if animation.side == "right" else "CROSS!") if animation.kind == "straight" else (
            f"{'L' if animation.side == 'left' else 'R'} HOOK!" if animation.kind == "hook" else
            f"{'L' if animation.side == 'left' else 'R'} UPPER!")
        y = 260 - int(age * 16)
        base.text(screen, fonts[3], label, (54, y), GOLD if animation.counter_hit else SIDE_COLORS[animation.side])
        if animation.counter_hit:
            base.text(screen, fonts[1], f"COUNTER +{COUNTER_DAMAGE}", (56, y + 52), GOLD)
    if dodge.weaving:
        label = "WEAVING →" if dodge.weave_origin == "left" else "← WEAVING"
        base.text(screen, fonts[1], label, (460, 260), CYAN)
    elif dodge.last_event and 0 <= now - dodge.last_event.timestamp < .8:
        event = dodge.last_event
        label = ("WEAVE L>R" if event.start_side == "left" else "WEAVE R>L") if event.kind == "weave" else (
            "DUCK LEFT" if event.side == "left" else "DUCK RIGHT")
        base.text(screen, fonts[1], label, (460, 260), CYAN)
    draw_evasion_feedback(screen, animation, now, fonts)
    pygame.draw.rect(screen, BG, (44, 556, 610, 27), border_radius=6)
    pygame.draw.rect(screen, CYAN, (46, 558, round(606 * defense.hp / 100), 23), border_radius=5)
    base.text(screen, fonts[2], f"내 HP {defense.hp} / 100   회피 {defense.evades}   막기 {defense.blocks}   피격 {defense.hits}", (58, 560), BG if defense.hp > 50 else INK)
    sample = defense_sample(guard, dodge)
    status = "회피 중 가드 무효" if sample.evading else "GUARD ON" if guard.active else "GUARD OPEN" if guard.tracked else "TRACKING WAIT"
    base.text(screen, fonts[2], status, (44, 598), CYAN if guard.active and not sample.evading else PINK)
    action = "회피 대기"
    if sample.evading:
        motion = "위빙" if sample.weaving else "더킹"
        action = f"← 왼쪽 {motion}" if sample.evade_side == "left" else f"오른쪽 {motion} →"
    base.text(screen, fonts[2], action, (210, 598), CYAN if sample.evading else MUTED)
    hint = "회피 중 새 공격 대기" if dodge.attack_blocked else "직선: 좌우 더킹  ·  훅/어퍼: 위빙"
    base.text(screen, fonts[2], hint, (350, 598), MUTED)
    draw_defense_cue(screen, now, fonts, guard, defense, match, ready, calibrating, opponent_evasion.phase(now))


def draw_evasion_feedback(screen, animation, now, fonts):
    strength = animation.evasion_strength(now)
    if not strength:
        return
    age = now - animation.evaded_at
    # 전투 중앙은 비워 두고, 아래쪽에 성공 결과를 크게 표시한다.
    panel = pygame.Surface((442, 91), pygame.SRCALPHA)
    pygame.draw.rect(panel, (8, 28, 39, 236), panel.get_rect(), border_radius=14)
    pygame.draw.rect(panel, CYAN, panel.get_rect(), 2, border_radius=14)
    title = "위빙 회피 성공!" if animation.evade_weaving else "더킹 회피 성공!"
    arrow = "←" if animation.evade_side == "left" else "→"
    label = f"{arrow}  {title}" if animation.evade_side == "left" else f"{title}  {arrow}"
    base.text(panel, fonts[0], label, ((442 - fonts[0].size(label)[0]) // 2, 10), CYAN)
    detail = "피해 0  ·  SLOW MOTION" if age < EVASION_SLOW_SECONDS else "피해 0  ·  회피 성공"
    base.text(panel, fonts[2], detail, ((442 - fonts[2].size(detail)[0]) // 2, 59), INK)
    panel.set_alpha(round(255 * strength))
    screen.blit(panel, (128, 444 - round(6 * min(1, age / .12))))


def draw_dodge_status(screen, dodge, fonts):
    pygame.draw.rect(screen, PANEL, (696, 552, 380, 76), border_radius=12)
    base.text(screen, fonts[2], f"더킹  L {dodge.counts['left']} / R {dodge.counts['right']}", (710, 560), CYAN)
    state = ("머리 보정 중" if dodge.state == "CALIBRATING" else "추적 대기" if not dodge.tracked else "위빙 중" if dodge.weaving else
             "더킹 중" if dodge.active else "아래로 숙이기" if dodge.state in ("LEFT", "RIGHT") else "중앙 구간")
    base.text(screen, fonts[2], state, (966, 560), INK)
    hint = ("편한 가드에서 머리를 1초 유지" if dodge.state == "CALIBRATING" else
            f"위빙 L→R {dodge.motions.get('weave_left_to_right', 0)} / R→L {dodge.motions.get('weave_right_to_left', 0)} · 낮게 건너가기")
    base.text(screen, fonts[2], hint, (710, 585), MUTED)
    pygame.draw.rect(screen, BG, (710, 612, 352, 5), border_radius=2)
    if dodge.state == "CALIBRATING":
        pygame.draw.rect(screen, CYAN, (710, 612, round(352 * dodge.calibration), 5), border_radius=2)
    else:
        extent = .55
        half = round(174 * dodge.threshold / extent)
        pygame.draw.rect(screen, (35, 100, 87), (710, 610, 176 - half, 9), border_radius=3)
        pygame.draw.rect(screen, (35, 100, 87), (886 + half, 610, 176 - half, 9), border_radius=3)
        inner = round(174 * dodge.center_threshold / extent)
        pygame.draw.rect(screen, (68, 78, 94), (886 - inner, 610, inner * 2, 9), border_radius=3)
        x = 886 - round(max(-extent, min(extent, dodge.offset)) / extent * 174)
        pygame.draw.circle(screen, CYAN if dodge.active else INK if dodge.tracked else MUTED, (x, 614), 5)


def draw_status(screen, side, status, y, fonts, hits):
    rect = pygame.Rect(696, y, 380, 91)
    color = SIDE_COLORS[side]
    draw_panel(screen, rect, color)
    label = tracking.punch_label(side, status.kind)
    base.text(screen, fonts[1], f"{'왼손' if side == 'left' else '오른손'} · {label}", (710, y + 10), color)
    base.text(screen, fonts[2], tracking.STATE_TEXT[status.state], (919, y + 12),
              CYAN if status.state == "READY" else INK)
    if status.state == "CALIBRATING":
        hint, progress = "주먹을 쥐고 가드에서 1초 유지", status.calibration
    elif status.state == "NEEDS_EXTENSION":
        hint, progress = f"[{1 if side == 'left' else 2}] 누르면 1초 뒤 보정 시작", 0
    elif status.state == "PREPARING_EXTENSION":
        hint, progress = f"{status.prepare_remaining:.1f}초 뒤 시작 · 이 팔을 뻗으세요", 1 - status.prepare_remaining
    elif status.state == "CAPTURING_EXTENSION":
        hint, progress = "보정 중: 뻗은 자세를 유지하세요", status.capture_progress
    elif status.state in ("EXTENDED", "RETURNING", "WAIT_GUARD"):
        hint, progress = "처음 가드로 회수해 다음 공격 준비", status.progress
    else:
        hint, progress = "가드에서 직선·훅·어퍼 · 타격 후 회수", status.progress
    base.text(screen, fonts[2], f"타격 {hits} · 공격 인식 {status.extended} · 회수 {status.completed}", (710, y + 36), INK)
    base.text(screen, fonts[2], hint, (710, y + 58), MUTED)
    pygame.draw.rect(screen, BG, (710, y + 82, 352, 4), border_radius=2)
    pygame.draw.rect(screen, color, (710, y + 82, int(352 * max(0, min(1, progress))), 4), border_radius=2)


def draw_head_zones(screen, frame, target, mirror, fonts):
    dodge = getattr(frame, "dodge", None)
    if dodge is None or dodge.anchor_x is None or dodge.calibration < 1:
        return
    height, width = frame.rgb.shape[:2]
    project_x = lambda x: (width - x if mirror else x) * target.width / width
    anchor = project_x(dodge.anchor_x)
    half = dodge.threshold * dodge.shoulder_width * target.width / width
    left = max(0, min(target.width, round(anchor - half)))
    right = max(0, min(target.width, round(anchor + half)))
    duck_line_y = dodge.duck_line_y if dodge.duck_line_y is not None else height / 3
    duck_y = max(0, min(target.height, round(duck_line_y * target.height / height)))
    overlay = pygame.Surface(target.size, pygame.SRCALPHA)
    overlay.fill((90, 100, 119, 45))
    for start, end in ((0, left), (right, target.width)):
        if end > start and duck_y < target.height:
            pygame.draw.rect(overlay, (52, 205, 153, 60), (start, duck_y, end - start, target.height - duck_y))
            pygame.draw.line(overlay, (68, 222, 219, 200), (start, duck_y), (end - 1, duck_y), 2)
    if dodge.weaving:
        low_y = round((dodge.anchor_y + dodge.weave_threshold * dodge.shoulder_width) * target.height / height)
        low_y = max(0, min(target.height, low_y))
        pygame.draw.rect(overlay, (52, 205, 153, 65), (left, low_y, right - left, target.height - low_y))
        base.text(overlay, fonts[2], "위빙 연결 중", (10, target.height - 25), CYAN)
    for x in (left, right):
        pygame.draw.line(overlay, (137, 157, 179, 100), (x, 0), (x, duck_y), 1)
        pygame.draw.line(overlay, (68, 222, 219, 200), (x, duck_y), (x, target.height), 2)
    labels = ((0, left, "더킹", duck_y + 6), (left, right, "중앙", 35),
              (right, target.width, "더킹", duck_y + 6))
    for start, end, label, label_y in labels:
        label_width = fonts[2].size(label)[0]
        if end - start >= label_width + 6 and label_y + fonts[2].get_height() < target.height:
            base.text(overlay, fonts[2], label, ((start + end - label_width) // 2, label_y), INK)
    if dodge.tracked:
        head_x = dodge.anchor_x + dodge.offset * dodge.shoulder_width * dodge.left_sign
        head_y = dodge.anchor_y + dodge.vertical * dodge.shoulder_width
        marker = (round(project_x(head_x)), round(head_y * target.height / height))
        pygame.draw.circle(overlay, CYAN if dodge.active else INK, marker, 7, 2)
        pygame.draw.circle(overlay, INK, marker, 2)
    screen.blit(overlay, target)


class CameraPreview:
    def __init__(self):
        self.sequence, self.mirror, self.surface = -1, None, None
        self.rect = pygame.Rect(696, 120, 380, 214)
        self.tracking_surface = None

    def update_image(self, frame, mirror):
        if self.sequence != frame.sequence or self.mirror != mirror:
            height, width = frame.rgb.shape[:2]
            surface = pygame.image.frombuffer(frame.rgb.tobytes(), (width, height), "RGB").convert()
            if mirror:
                surface = pygame.transform.flip(surface, True, False)
            scale = min(self.rect.width / width, self.rect.height / height)
            self.surface = pygame.transform.smoothscale(surface, (int(width * scale), int(height * scale)))
            self.sequence, self.mirror = frame.sequence, mirror

    def draw(self, screen, frame, mirror, fresh, fonts, demo):
        pygame.draw.rect(screen, PANEL, self.rect, border_radius=12)
        if frame is not None:
            self.update_image(frame, mirror)
            target = self.surface.get_rect(center=self.rect.center)
            screen.blit(self.surface, target)
            if fresh:
                tracking.draw_tracking_overlay(screen, frame, target, mirror)
                draw_head_zones(screen, frame, target, mirror, fonts)
            pygame.draw.rect(screen, BG, (704, 126, 162, 25), border_radius=6)
            base.text(screen, fonts[2], f"CAM {frame.fps:.1f} FPS", (712, 129), CYAN)
        else:
            title = "KEYBOARD DEMO" if demo else "카메라 준비 중…"
            base.text(screen, fonts[0], title, (718, 164), CYAN)
            if demo:
                base.text(screen, fonts[2], "F/J 직선 · H/K 훅 · U/I 어퍼", (718, 209), MUTED)
                base.text(screen, fonts[2], "앞 키=왼손 / 뒤 키=오른손", (718, 238), MUTED)
                base.text(screen, fonts[2], "누르면 공격 · 놓으면 가드 회수", (718, 267), MUTED)
                base.text(screen, fonts[2], "G 가드 · A/D + S 더킹", (718, 296), CYAN)
            else:
                base.wrapped_text(screen, fonts[1], "양쪽 어깨와 주먹이 화면에 들어오게 서세요.", 718, 213, 335, MUTED)

    def draw_compact(self, screen, frame, mirror, fresh, fonts, demo):
        panel = pygame.Surface((250, 164), pygame.SRCALPHA)
        panel.fill((10, 18, 30, 222))
        if frame is not None:
            self.update_image(frame, mirror)
            size = self.surface.get_size()
            scale = min(246 / size[0], 136 / size[1])
            image = pygame.transform.smoothscale(self.surface, (round(size[0] * scale), round(size[1] * scale)))
            target = image.get_rect(center=(125, 94))
            panel.blit(image, target)
            if fresh:
                tracking.draw_tracking_overlay(panel, frame, target, mirror)
                draw_head_zones(panel, frame, target, mirror, fonts)
            label = f"CAM {frame.fps:.0f} FPS · {'인식 중' if fresh else '추적 대기'}"
        else:
            label = "KEYBOARD DEMO" if demo else "카메라 준비 중"
            lines = ("F/J 직선 · H/K 훅", "U/I 어퍼 · G 가드", "A/D + S 더킹·위빙") if demo else (
                "머리·어깨·양손을", "화면에 보여주세요", "F1 상세 보정 화면")
            for i, line in enumerate(lines):
                base.text(panel, fonts[2], line, (12, 48 + i * 30), INK)
        base.text(panel, fonts[2], label, (12, 4), CYAN if fresh or demo else GOLD)
        pygame.draw.rect(panel, (66, 84, 100), panel.get_rect(), 1, border_radius=8)
        screen.blit(panel, (826, 120))


def render_arena(screen, scene, session, animation, now, fonts, arms, preview, frame, mirror, fresh,
                 demo, notice, dodge, guard, defense, match, ready, opponent_evasion, *, show_preview=True):
    scene.draw(screen, animation, now, arms, dodge, guard, defense, opponent_evasion.offset(now))
    draw_panel(screen, pygame.Rect(12, 8, 444, 96), CYAN)
    draw_panel(screen, pygame.Rect(644, 8, 444, 96), PINK)
    for player, x, hp, title, subtitle, color in (
            (True, 28, defense.hp, "PLAYER", "SOUTHPAW", CYAN),
            (False, 660, session.opponent_hp, "SHADOW", "CHALLENGER", PINK)):
        base.text(screen, fonts[0], title, (x, 13), INK)
        base.text(screen, fonts[2], subtitle, (x + 157, 25), MUTED)
        draw_vitality(screen, pygame.Rect(x, 53, 412, 17), hp, PINK if hp <= 20 else color,
                      reverse=not player)
        base.text(screen, fonts[2], f"HP  {hp:03d} / 100", (x, 76), color)
        base.text(screen, fonts[2], "01  /  BOXING", (x + 299, 76), MUTED)
    seconds = math.ceil(match.remaining(now))
    timer = f"{seconds // 60}:{seconds % 60:02d}"
    draw_panel(screen, pygame.Rect(471, 8, 158, 96))
    pygame.draw.line(screen, GOLD, (494, 8), (606, 8), 2)
    base.text(screen, fonts[2], "ROUND 01", (550 - fonts[2].size("ROUND 01")[0] // 2, 16), GOLD)
    base.text(screen, fonts[3], timer, (550 - fonts[3].size(timer)[0] // 2, 34), PINK if seconds <= 10 else INK)
    if show_preview:
        preview.draw_compact(screen, frame, mirror, fresh, fonts, demo)
    sample = defense_sample(guard, dodge)
    status = "WEAVING" if sample.weaving else "DUCKING" if sample.evading else "GUARD ON" if guard.active else "GUARD OPEN"
    draw_panel(screen, pygame.Rect(24, 121, 166, 34))
    pygame.draw.circle(screen, CYAN if guard.active or sample.evading else GOLD, (39, 138), 3)
    base.text(screen, fonts[2], status, (51, 127), CYAN if guard.active or sample.evading else GOLD)
    base.text(screen, fonts[2], "SHADOW FIGHTER", (26, 164), (155, 176, 194))
    if match.running and session.counter_open(now):
        base.text(screen, fonts[1], f"COUNTER +{COUNTER_DAMAGE}", (26, 195), GOLD)
    age = now - animation.last_hit
    if animation.opponent_evaded_at > animation.last_hit and 0 <= now - animation.opponent_evaded_at < .5:
        base.text(screen, fonts[3], "MISS!", (40, 250), GOLD)
    elif 0 <= age < .65:
        label = ("JAB!" if animation.side == "right" else "CROSS!") if animation.kind == "straight" else animation.kind.upper() + "!"
        base.text(screen, fonts[3], label, (40, 250 - round(age * 15)), GOLD if animation.counter_hit else CYAN)
    if match.running and 0 <= now - match.started_at < .8:
        title = "FIGHT!"
        base.text(screen, fonts[3], title, (550 - fonts[3].size(title)[0] // 2, 186), GOLD)
    draw_evasion_feedback(screen, animation, now, fonts)
    draw_panel(screen, pygame.Rect(20, 550, 1060, 134))
    message, color = defense_cue_message(guard, defense, match, ready,
                                       bool(frame and frame.calibration_active), opponent_evasion.phase(now))
    base.text(screen, fonts[1], message, (40, 563), color)
    if defense.phase == "WINDUP":
        progress = max(0, min(1, 1 - (defense.impact_at - now) / defense.attack_windup))
        pygame.draw.rect(screen, (48, 43, 49), (40, 598, 1020, 3))
        pygame.draw.rect(screen, PINK, (40, 598, round(1020 * progress), 3))
    stats = f"타격 {session.total:02d}   회피 {defense.evades:02d}   막기 {defense.blocks:02d}   피격 {defense.hits:02d}"
    base.text(screen, fonts[2], stats, (40, 610), INK)
    pygame.draw.line(screen, (43, 62, 81), (40, 637), (1060, 637))
    controls = "F/J 직선 · H/K 훅 · U/I 어퍼 · G 가드 · A/D+S 회피" if demo else "1/2 직선 · 3/4 훅 · 5/6 어퍼 보정 · B 머리 · M 거울"
    base.text(screen, fonts[2], controls, (40, 643), MUTED)
    base.text(screen, fonts[2], "SPACE 시작 · R 재시작 · F1 시점 · F11 전체화면", (638, 643), INK)
    guidance = notice or (frame.calibration_message if frame and not match.started else "")
    if guidance:
        guide = pygame.Surface((760, 65), pygame.SRCALPHA)
        pygame.draw.rect(guide, (8, 18, 28, 235), guide.get_rect(), border_radius=10)
        base.wrapped_text(guide, fonts[2], guidance, 14, 10, 732, PINK if notice else CYAN)
        screen.blit(guide, (26, 477))
    elif not match.started:
        base.text(screen, fonts[2], "오른쪽 웹캠과 양손 보정 상태를 확인하세요", (40, 515), INK)


def render_details(screen, session, animation, now, fonts, arms, preview, frame, mirror, fresh, demo, notice, dodge, guard,
                   defense, match, ready, opponent_evasion):
    screen.fill(BG)
    base.text(screen, fonts[0], "SHADOW FIGHTER", (24, 23), INK)
    base.text(screen, fonts[2], "통합 공격·방어 · SOUTHPAW", (26, 63), CYAN)
    card(screen, pygame.Rect(430, 18, 194, 80), "TOTAL HITS", f"{session.total:03d}", fonts)
    for side, x, title in (("right", 636, "오른손 잽 / 훅 / 어퍼"), ("left", 862, "왼손 크로스 / 훅 / 어퍼")):
        counts = session.by_kind[side]
        value = f"{counts['straight']} / {counts['hook']} / {counts['uppercut']}"
        card(screen, pygame.Rect(x, 18, 214, 80), title, value, fonts, SIDE_COLORS[side])
    draw_stage(screen, animation, now, fonts, dodge, guard, defense, match, ready, arms, session, opponent_evasion,
               calibrating=bool(frame and frame.calibration_active))
    preview.draw(screen, frame, mirror, fresh, fonts, demo)
    draw_status(screen, "right", arms["right"], 348, fonts, session.hits["right"])
    draw_status(screen, "left", arms["left"], 451, fonts, session.hits["left"])
    draw_dodge_status(screen, dodge, fonts)
    base.text(screen, fonts[2], "F1 경기 화면 · F11 전체화면", (710, 675), MUTED)
    if notice:
        base.wrapped_text(screen, fonts[2], notice, 710, 292, 350, PINK)
    elif frame and not match.started and frame.calibration_message:
        base.wrapped_text(screen, fonts[2], frame.calibration_message, 710, 292, 350, CYAN)
    controls = "F/J 직선  H/K 훅  U/I 어퍼  G 가드  A/D+S 회피" if demo else "보정 1/2 직선 · 3/4 훅 · 5/6 어퍼 (왼손/오른손)"
    base.text(screen, fonts[2], controls, (26, 650), INK)
    footer = "ESC: 종료  |  촬영 영상 저장 없음" if demo else "B 머리 보정 · C 초기화 · M 거울 보기 · ESC 종료"
    base.text(screen, fonts[2], footer, (26, 675), MUTED)


def draw_tracking_panel(screen, session, fonts, arms, preview, frame, mirror, fresh, demo, notice, dodge, match, ready):
    """기존 웹캠·양손 판정 패널을 경기 오른쪽에 항상 표시한다."""
    if preview.tracking_surface is None:
        preview.tracking_surface = pygame.Surface(GAME_SIZE)
    panel = preview.tracking_surface
    panel.fill(BG)
    base.text(panel, fonts[0], "내 동작 인식", (696, 23), INK)
    pygame.draw.circle(panel, CYAN if ready or match.running else GOLD, (1030, 38), 3)
    base.text(panel, fonts[2], "LIVE" if frame is not None else "DEMO" if demo else "CAM",
              (1041, 27), MUTED)
    pygame.draw.line(panel, (45, 63, 82), (696, 103), (1076, 103))
    status = ("그로기 · 경기 시간 정지" if match.paused else
              "실시간 판정 · 경기 진행 중" if match.running else "준비 완료 · SPACE로 시작" if ready else
              "웹캠을 보며 양손을 보정하세요")
    base.text(panel, fonts[2], status, (698, 72), CYAN if ready or match.running else GOLD)
    preview.draw(panel, frame, mirror, fresh, fonts, demo)
    draw_status(panel, "right", arms["right"], 348, fonts, session.hits["right"])
    draw_status(panel, "left", arms["left"], 451, fonts, session.hits["left"])
    draw_dodge_status(panel, dodge, fonts)
    guidance = notice or (frame.calibration_message if frame and not match.started else "")
    if guidance:
        base.wrapped_text(panel, fonts[2], guidance, 710, 292, 350, PINK if notice else CYAN)
    controls = "F/J 직선 · H/K 훅 · U/I 어퍼" if demo else "1/2 직선 · 3/4 훅 · 5/6 어퍼 보정"
    base.text(panel, fonts[2], controls, (698, 645), INK)
    base.text(panel, fonts[2], "B 머리 · C 초기화 · M 거울", (698, 674), MUTED)
    screen.blit(panel, (GAME_SIZE[0], 0), pygame.Rect(680, 0, TRACKING_WIDTH, GAME_SIZE[1]))
    pygame.draw.line(screen, (54, 71, 88), (GAME_SIZE[0], 0), (GAME_SIZE[0], GAME_SIZE[1]), 2)


def game_surface(screen):
    """인식 패널과 별개로 경기·결과 화면이 그려질 영역."""
    return screen.subsurface((0, 0, *GAME_SIZE)) if screen.get_width() >= CANVAS_SIZE[0] else screen


def match_result_visible(match, animation, now):
    return (match.result is not None and animation.knockout.result_ready(now)
            and not animation.player_impact(now).flash and not animation.special_impact_strength(now))


def draw_groggy_overlay(screen, session, now, fonts, *, detail_view=False):
    groggy = session.groggy
    if session.player_revival.active:
        return
    if not groggy.active and not groggy.fight_visible(now):
        return
    center = (349, 310) if detail_view else (550, 265)
    if groggy.fight_visible(now):
        title, detail = "FIGHT!", f"상대 HP {groggy.revive_hp} · 경기 재개"
    elif groggy.phase == "RISING":
        title, detail = "GET UP!", f"HP {groggy.revive_hp}으로 복귀 · 시간 정지"
    elif groggy.phase == "COUNT":
        title, detail = str(groggy.countdown(now)), "DOWN COUNT · 경기 시간 정지"
    else:
        title, detail = "DOWN!", "카운트 준비 · 경기 시간 정지"
    panel = pygame.Surface((330, 148), pygame.SRCALPHA)
    pygame.draw.rect(panel, (6, 13, 25, 220), panel.get_rect(), border_radius=14)
    pygame.draw.rect(panel, GOLD, panel.get_rect(), 2, border_radius=14)
    text = fonts[3].render(title, True, GOLD)
    if groggy.phase == "COUNT":
        text = pygame.transform.smoothscale(text, (round(text.get_width() * 1.5), round(text.get_height() * 1.5)))
    panel.blit(text, text.get_rect(center=(165, 56)))
    base.text(panel, fonts[2], detail, ((330 - fonts[2].size(detail)[0]) // 2, 116), INK)
    screen.blit(panel, panel.get_rect(center=center))


def draw_player_revival_overlay(screen, session, now, fonts, *, demo=False, detail_view=False):
    revival = session.player_revival
    if not revival.active:
        if revival.fight_visible(now) and not session.groggy.active:
            panel = pygame.Surface((330, 130), pygame.SRCALPHA)
            pygame.draw.rect(panel, (7, 21, 30, 230), panel.get_rect(), border_radius=14)
            label = fonts[3].render("FIGHT!", True, GOLD)
            panel.blit(label, label.get_rect(center=(165, 42)))
            base.text(panel, fonts[1], "내 HP 20 · 경기 재개", (58, 92), CYAN)
            screen.blit(panel, panel.get_rect(center=(349, 340) if detail_view else (550, 285)))
        return
    panel = pygame.Surface((440, 300), pygame.SRCALPHA)
    pygame.draw.rect(panel, (9, 19, 32, 240), panel.get_rect(), border_radius=16)
    pygame.draw.rect(panel, CYAN, panel.get_rect(), 2, border_radius=16)
    title = fonts[0].render("부활 준비 · HP 20", True, CYAN)
    panel.blit(title, title.get_rect(center=(220, 30)))
    count = revival.countdown(now)
    countdown = fonts[3].render(f"다운 카운트  {count}", True, PINK if count <= 3 else GOLD)
    panel.blit(countdown, countdown.get_rect(center=(220, 86)))
    progress = fonts[0].render(f"손 비비기  {revival.progress:.1f} / {RUB_SECONDS:.0f}초", True, CYAN)
    panel.blit(progress, progress.get_rect(center=(220, 145)))
    message = ("V를 5초간 누르세요" if demo else "가슴 앞에서 양손을 합장하세요" if not revival.prayer else
               "비비는 중… 계속 비벼주세요" if revival.rubbing else "합장한 손바닥을 서로 비벼주세요")
    base.text(panel, fonts[1], message, ((440 - fonts[1].size(message)[0]) // 2, 183), INK)
    pygame.draw.rect(panel, (39, 55, 74), (24, 222, 392, 12), border_radius=5)
    if revival.progress:
        pygame.draw.rect(panel, CYAN, (24, 222, round(392 * revival.progress / RUB_SECONDS), 12), border_radius=5)
    detail = f"{DOWN_COUNT_SECONDS:.0f}초 안에 완료하지 못하면 KO 패배 · 경기 시간 정지"
    base.text(panel, fonts[2], detail, ((440 - fonts[2].size(detail)[0]) // 2, 263), MUTED)
    screen.blit(panel, panel.get_rect(center=(349, 350) if detail_view else (550, 300)))


def draw_special_meter(screen, session, fonts, *, demo=False, detail_view=False):
    special = session.special
    color = GOLD if special.ready or special.active else CYAN
    title = (f"필살기!  {min(special.step + 1, 3)} / 3" if special.active else
             "필살기 READY!" if special.ready else f"필살기  회피 {special.charge} / {REQUIRED_EVADES}")
    if detail_view:
        if special.ready:
            title += "  T 길게" if demo else "  왼손 V"
        panel = pygame.Surface((386, 24), pygame.SRCALPHA)
        panel.fill((7, 17, 30, 235))
        base.text(panel, fonts[2], title, (8, 3), color)
        for index in range(REQUIRED_EVADES):
            pygame.draw.rect(panel, color if index < special.charge or special.active else (42, 58, 74),
                             (244 + index * 34, 8, 29, 7), border_radius=2)
        screen.blit(panel, (26, 87))
        return
    panel = pygame.Surface((356, 92), pygame.SRCALPHA)
    draw_panel(panel, panel.get_rect(), color)
    base.text(panel, fonts[1], title, (12, 8), color)
    for index in range(REQUIRED_EVADES):
        pygame.draw.rect(panel, color if index < special.charge or special.active else (42, 58, 74),
                         (12 + index * 84, 40, 78, 8), border_radius=3)
    hint = ("왼손 어퍼 → 오른손 훅 → 왼손 크로스" if special.active else
            "T 길게: 발동" if special.ready and demo else
            "왼손 브이(V)를 0.25초 유지" if special.ready else "상대 공격 회피 성공으로 충전")
    base.text(panel, fonts[2], hint, (12, 60), INK)
    screen.blit(panel, (718, 424))


def render(screen, session, animation, now, fonts, arms, preview, frame, mirror, fresh, demo, notice, dodge, guard,
           defense, match, ready, opponent_evasion, *, arena=None, detail_view=False):
    has_sidebar = screen.get_width() >= CANVAS_SIZE[0]
    stage = game_surface(screen)
    if arena is not None and not detail_view:
        render_arena(stage, arena, session, animation, now, fonts, arms, preview, frame, mirror, fresh,
                     demo, notice, dodge, guard, defense, match, ready, opponent_evasion, show_preview=not has_sidebar)
    else:
        render_details(stage, session, animation, now, fonts, arms, preview, frame, mirror, fresh, demo, notice, dodge,
                       guard, defense, match, ready, opponent_evasion)
    if not animation.knockout.active(now) and not session.player_revival.active:
        draw_special_meter(stage, session, fonts, demo=demo, detail_view=detail_view)
    draw_special_overlay(stage, animation, now, fonts,
                         (44, 231, 610, 319) if detail_view else (0, 104, GAME_SIZE[0], 446))
    draw_groggy_overlay(stage, session, now, fonts, detail_view=detail_view)
    draw_player_revival_overlay(stage, session, now, fonts, demo=demo, detail_view=detail_view)
    if has_sidebar:
        draw_tracking_panel(screen, session, fonts, arms, preview, frame, mirror, fresh, demo, notice, dodge, match, ready)


def scripted_defense_keys(defense, now):
    if defense.attack == 4 and defense.phase == "RESULT":
        return {defense.required_evade_side: True}  # 도착한 쪽에 머물면서 일어나 위빙을 끝낸다.
    if defense.phase != "WINDUP" or defense.attack == 1:
        return {}
    side = defense.required_evade_side
    if defense.attack in (2, 3):
        return {side: True, "down": True}
    origin = "right" if side == "left" else "left"
    remaining = defense.impact_at - now
    return {origin if remaining > .34 else side: True, "down": True}


def resolve_opponent_attack(defense, match, session, now):
    if session.opponent_defeated or not match.allows_defense_update(now, defense.impact_at):
        return None
    result = defense.update(now)
    if result is not None:
        session.record_defense(result)
    return result


def update_special_move(session, animation, match, now, hp, captured_at, trigger_active, *, opponent_evasion=None):
    special = session.special
    running = (match.running and now < match.deadline and hp > 0 and not session.opponent_defeated)
    if special.observe_trigger(captured_at, trigger_active, now, running=running):
        session.counter_at = None
        animation.start_special(now)
        print(json.dumps({"special": "activated", "uses": special.uses}), flush=True)
    if (running and special.active and opponent_evasion is not None
            and opponent_evasion.dodges_between(special.started_at, now)):
        special.cancel(now)
        session.opponent_evades += 1
        animation.interrupt_special(now)
        print(json.dumps({"special": "interrupted", "reason": "opponent_evaded",
                          "opponent_hp": session.opponent_hp}), flush=True)
        return True
    was_active = special.active
    for action in special.advance(now, running=running):
        if action.phase == "launch":
            animation.punches[action.side].start(now, action.kind, timing=special.timing)
            animation.hit(action.side, now, action.kind, timing=special.timing)
        elif action.phase == "contact":
            damage = session.special_hit(action.side, action.kind, now)
            print(json.dumps({"special": "hit", "side": action.side, "kind": action.kind,
                              "damage": damage, "opponent_hp": session.opponent_hp}), flush=True)
        elif action.phase == "returned":
            session.returns[action.side] += 1
    if was_active and not running:
        animation.pending_impacts.clear()
    animation.scripted_punches = special.active
    animation.special_active = special.active
    animation.special_step = min(special.step, 2)
    return False


def resume_combat(session, animation, defense, match, opponent_evasion, now):
    session.last_attempt_at = max(session.last_attempt_at, now)
    session.counter_at = None
    animation.finish_revival()
    animation.received_at = None
    opponent_evasion.windows.clear()
    defense.cancel(force=True)
    defense.reset_tracking()
    defense.start(now)
    match.resume(now)


def update_match_flow(session, animation, defense, match, opponent_evasion, now, *,
                      prayer=None, captured_at=None, demo_rubbing=None):
    player = session.player_revival
    if player.active:
        if player.expire(now):
            match.resume(now)
            return match.update(now, defense.hp, session.opponent_hp)
        if captured_at is not None and player.observe(captured_at, prayer, demo_rubbing=demo_rubbing):
            defense.hp = 20
            player.finish(now)
            resume_combat(session, animation, defense, match, opponent_evasion, now)
            print(json.dumps({"player_revival": 20, "remaining": round(match.remaining(now), 3)}), flush=True)
        return None
    if (match.running and defense.hp <= 0 and session.opponent_hp > 0 and not player.used
            and match.remaining(now) > 0):
        player.begin(now)
        match.pause(now)
        defense.finish()
        animation.player_downed = True
        animation.pending_impacts.clear()
        session.counter_at = None
        print(json.dumps({"player_down": 1, "revive_hp": 20, "rub_seconds": RUB_SECONDS,
                          "count_seconds": DOWN_COUNT_SECONDS}), flush=True)
        return None
    groggy = session.groggy
    if groggy.active:
        event = groggy.update(now)
        if event == "rise":
            animation.knockout.get_up(now)
        elif event == "resume":
            session.opponent_hp = groggy.revive_hp
            resume_combat(session, animation, defense, match, opponent_evasion, now)
            print(json.dumps({"revival": session.opponent_hp, "remaining": round(match.remaining(now), 3)}), flush=True)
        return None
    if (match.running and defense.hp > 0 and session.opponent_defeated and not groggy.used
            and match.remaining(now) > 0):
        remaining = match.remaining(now)
        animation.start_knockout(now)
        groggy.begin(remaining, animation.knockout.started_at)
        match.pause(now)
        defense.finish()
        session.counter_at = None
        print(json.dumps({"down": 1, "remaining": round(remaining, 3),
                          "count_seconds": groggy.wait_seconds, "revive_hp": groggy.revive_hp}), flush=True)
        return None
    result = match.update(now, defense.hp, session.opponent_hp)
    if result:
        if result.reason == "ko" and session.opponent_defeated:
            animation.start_knockout(now)
        if defense.hp > 0:
            defense.finish()
    return result


def run(args):
    worker = None
    if args.self_test:
        os.environ["SDL_VIDEODRIVER"] = "dummy"
    pygame.display.init()
    pygame.font.init()
    display = GameDisplay(headless=args.self_test)
    screen = display.canvas
    pygame.display.set_caption("Shadow Fighter | Over The Shoulder Boxing")
    fonts = base.fonts()
    font_path = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / "malgun.ttf"
    fonts.append(pygame.font.Font(str(font_path) if font_path.exists() else None, 48))
    clock, started = pygame.time.Clock(), time.perf_counter()
    demo = args.demo or args.self_test
    keyboard = KeyboardInput(started) if demo else None
    session, animation, preview = SandbagSession(), BoxingAnimation(), CameraPreview()
    arena, detail_view = ArenaScene(), False
    empty_dodge = DodgeDetector().snapshot()
    defense = DefensePractice(SELF_TEST_ORDER if args.self_test else None)
    match = MatchRound()
    opponent_evasion = OpponentEvasion()
    self_test_results = []
    self_test_frame = 0
    self_test_final_start, self_test_mid_hp = None, None
    guard = GuardStatus(started, False)
    if args.self_test:
        match.start(started)
        defense.start(started)
    mirror, awaiting_reset, running = not args.no_mirror, False, True
    curve_requested_at = None
    punch_sound, damage_sound = make_sounds(args.mute or args.self_test)
    special_charge_sound, special_hit_sound = make_special_sounds(args.mute or args.self_test)
    music = BackgroundMusic(disabled=args.mute or args.self_test)
    try:
        if not demo:
            worker = tracking.PunchWorker(base.model_bytes(), tracking.gesture_model_bytes(), args,
                                          publish_events=True, profile_path=tracking.PROFILE_PATH,
                                          enable_curve_calibration=True)
            empty_arms = worker.detector.snapshot()
            worker.start()
        while running:
            if args.self_test:
                # 자동 입력은 고정 간격으로 진행해 렌더링 부하에 짧은 키 구간이 건너뛰지 않게 한다.
                dt = 1 / 60
                self_test_frame += 1
                now = started + self_test_frame * dt
            else:
                dt = min(clock.tick(60) / 1000, .05)
                now = time.perf_counter()
            start_requested = False
            for event in pygame.event.get():
                if event.type == pygame.QUIT or event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_F11:
                        display.toggle_fullscreen()
                    elif event.key == pygame.K_F1:
                        detail_view = not detail_view
                    elif event.key == pygame.K_m:
                        mirror = not mirror
                    elif event.key == pygame.K_n:
                        music.toggle()
                    elif event.key == pygame.K_LEFTBRACKET:
                        music.set_volume(music.volume - .05)
                    elif event.key == pygame.K_RIGHTBRACKET:
                        music.set_volume(music.volume + .05)
                    elif event.key == pygame.K_SPACE:
                        start_requested = True
                    elif worker and event.key == pygame.K_c:
                        worker.reset_event.set()
                        awaiting_reset = True
                        curve_requested_at = None
                        session, animation = SandbagSession(), BoxingAnimation()
                        defense = DefensePractice()
                        match = MatchRound()
                        opponent_evasion = OpponentEvasion()
                    elif worker and event.key == pygame.K_b:
                        worker.dodge_reset_event.set()
                    elif worker and event.key in (pygame.K_1, pygame.K_KP1):
                        worker.reference_requests.put(("left", time.perf_counter()))
                    elif worker and event.key in (pygame.K_2, pygame.K_KP2):
                        worker.reference_requests.put(("right", time.perf_counter()))
                    elif (worker and event.key in tracking.CURVE_KEY_BINDINGS
                          and not match.started and not awaiting_reset):
                        curve_requested_at = time.perf_counter()
                        worker.curve_requests.put((*tracking.CURVE_KEY_BINDINGS[event.key], curve_requested_at))
                    elif demo and event.key == pygame.K_r:
                        keyboard = KeyboardInput(now)
                        session, animation = SandbagSession(), BoxingAnimation()
                        defense = DefensePractice()
                        match = MatchRound()
                        opponent_evasion = OpponentEvasion()
                    elif worker and event.key == pygame.K_r:
                        defense = DefensePractice()
                        session, animation = SandbagSession(), BoxingAnimation()
                        match = MatchRound()
                        opponent_evasion = OpponentEvasion()
            frame, notice, fresh, events, dodge_events = None, "", True, [], []
            if worker:
                frame, error = worker.snapshot()
                fresh = frame is not None and now - frame.captured_at <= .5 and not error
                while True:
                    try:
                        kind, payload = worker.event_queue.get_nowait()
                    except queue.Empty:
                        break
                    if kind == "reset":
                        events.clear()
                        dodge_events.clear()
                        session, animation = SandbagSession(), BoxingAnimation()
                        defense = DefensePractice()
                        match = MatchRound()
                        opponent_evasion = OpponentEvasion()
                        awaiting_reset = False
                    elif kind == "dodge_reset":
                        dodge_events.clear()
                        defense.reset_tracking()
                    elif kind == "defense" and not awaiting_reset:
                        defense.observe(payload)
                    elif kind == "dodge" and not awaiting_reset and fresh and now - payload.timestamp <= .5:
                        dodge_events.append(payload)
                    elif kind == "punch" and not awaiting_reset:
                        events.append(payload)
                if error:
                    notice = error
                elif not fresh and frame:
                    notice = "영상이 잠시 늦어지고 있습니다."
                elif awaiting_reset:
                    notice = "초기화 중…"
                arms = frame.arms if frame else empty_arms
                dodge = frame.dodge if frame and frame.dodge else empty_dodge
                guard = frame.guard if fresh and frame.guard else GuardStatus(now, False)
            else:
                held = pygame.key.get_pressed()
                if args.self_test:
                    elapsed = now - started
                    keys = {"right": .1 <= elapsed < .45, "left": .8 <= elapsed < 1.15,
                            "left_hook": 1.6 <= elapsed < 1.95, "right_hook": 2.4 <= elapsed < 2.75,
                            "left_uppercut": 3.5 <= elapsed < 3.9, "right_uppercut": 4.6 <= elapsed < 5.0}
                    if opponent_evasion.phase(now) == "dodge" and session.opponent_evades == 0:
                        keys["left_hook"] = True
                    if self_test_final_start is not None:
                        final_elapsed = now - (session.groggy.resumed_at if session.groggy.resumed_at is not None
                                               else self_test_final_start)
                        slot = int(final_elapsed / .52)
                        if slot < 6 and final_elapsed % .52 < .27:
                            keys["left_hook" if slot % 2 == 0 else "right_uppercut"] = True
                else:
                    keys = {"right": held[pygame.K_j], "left": held[pygame.K_f],
                            "left_hook": held[pygame.K_h], "right_hook": held[pygame.K_k],
                            "left_uppercut": held[pygame.K_u], "right_uppercut": held[pygame.K_i]}
                dodge_keys = (scripted_defense_keys(defense, now)
                              if args.self_test else {"left": held[pygame.K_a], "right": held[pygame.K_d], "down": held[pygame.K_s]})
                dodge_events = keyboard.update_dodge(now, dt, dodge_keys)
                dodge = keyboard.dodge_detector.snapshot()
                punch_events = keyboard.update(now, dt, keys, suppress_attack=dodge.attack_blocked)
                events = [PunchDelivery(event, now) for event in punch_events]
                arms = keyboard.detector.snapshot()
                guarding = (defense.attack <= 1 if args.self_test else held[pygame.K_g]) and not any(p > .2 for p in keyboard.progress.values())
                guard = GuardStatus(now, True, bool(guarding), bool(guarding))
                defense.observe(defense_sample(guard, dodge))
            ready = (fresh and guard.tracked and dodge.tracked and dodge.calibration >= 1
                     and all(arm.reference_ready for arm in arms.values()) and not awaiting_reset)
            if worker:
                # 키 입력 직후 이전 프레임을 읽어도 보정 도중 경기를 시작하지 않는다.
                ready = (ready and not frame.calibration_active
                         and (curve_requested_at is None or frame.captured_at >= curve_requested_at))
            if start_requested and not match.started and ready:
                match.start(now)
                defense.start(now)
            result = None
            for delivery in events:
                event = delivery.event
                if match.paused and event.phase == "extended":
                    continue
                if (not match.paused and match.deadline is not None and event.timestamp >= match.deadline
                        or match.result and match.result.reason == "time"):
                    continue
                # 한 프레임에 들어온 방어와 펀치도 실제 공격 도착 시각 순서로 처리한다.
                if event.phase == "extended" and defense.phase == "WINDUP" and event.timestamp > defense.impact_at:
                    result = resolve_opponent_attack(defense, match, session, now)
                delivered_at = now if args.self_test else time.perf_counter()
                dispatched = dispatch_punch(session, delivery, delivered_at, match.started_at, defense.hp,
                                            opponent_evading=opponent_evasion.dodges_at(event.timestamp))
                if dispatched.hit:
                    animation.hit(event.side, now, event.kind, counter=dispatched.counter)
                    print(json.dumps({"hit": tracking.punch_name(event.side, event.kind), "side": event.side, "cycle": event.cycle,
                                      "damage": dispatched.damage, "opponent_hp": session.opponent_hp,
                                      "counter": dispatched.counter, "total": session.total}), flush=True)
                elif event.phase == "extended":
                    if dispatched.reason == "opponent_evaded":
                        animation.opponent_evaded_at = now
                    print(json.dumps({"punch_not_applied": tracking.punch_name(event.side, event.kind),
                                      "cycle": event.cycle, "reason": dispatched.reason,
                                      "capture_age": round(delivered_at - event.timestamp, 3),
                                      "queue_age": round(delivered_at - delivery.recognized_at, 3)}), flush=True)
            for event in dodge_events:
                print(json.dumps({"dodge": event.side, "kind": event.kind, "start_side": event.start_side,
                                  "cycle": event.cycle}), flush=True)
            if result is None:
                result = resolve_opponent_attack(defense, match, session, now)
            if result:
                if result.evaded:
                    animation.receive_evasion(now, result.evade_side, result.weaving)
                if result.damage:
                    animation.receive_hit(now, result.required_side)
                    if damage_sound:
                        damage_sound.play()
                if args.self_test:
                    self_test_results.append((defense.attack_kind, result.outcome, result.wrong_evasion, result.weaving))
                    if len(self_test_results) == len(SELF_TEST_ORDER):
                        self_test_final_start, self_test_mid_hp = now, session.opponent_hp
                print(json.dumps({"defense": result.outcome, "attack": result.attack,
                                  "opponent_punch": defense.attack_kind,
                                  "evade_side": result.evade_side, "required_side": result.required_side,
                                  "wrong_direction": result.wrong_direction,
                                  "wrong_evasion": result.wrong_evasion, "weaving": result.weaving,
                                  "damage": result.damage, "hp": result.hp}), flush=True)
            trigger_active = (fresh and not awaiting_reset and left_v_sign(frame.hands) if worker else
                              not args.self_test and bool(held[pygame.K_t]))
            special_uses_before = session.special.uses
            special_interrupted = update_special_move(
                session, animation, match, now, defense.hp,
                frame.captured_at if worker and frame else now, trigger_active, opponent_evasion=opponent_evasion)
            if special_interrupted:
                for sound in (special_charge_sound, special_hit_sound):
                    if sound:
                        sound.stop()
            if session.special.uses > special_uses_before and session.special.active and special_charge_sound:
                special_charge_sound.play()
            prayer = None
            if worker and fresh and frame and frame.rgb is not None and session.player_revival.active:
                height, width = frame.rgb.shape[:2]
                prayer = prayer_observation(frame.pose, frame.hands, width, height)
            match_result = update_match_flow(
                session, animation, defense, match, opponent_evasion, now,
                prayer=prayer, captured_at=frame.captured_at if worker and fresh else now,
                demo_rubbing=None if worker else bool(held[pygame.K_v]))
            if match_result:
                print(json.dumps({"result": asdict(match_result)}), flush=True)
            if match.running and defense.phase == "WAIT" and defense.next_at is not None:
                opponent_evasion.consider(now, min(defense.next_at, match.deadline),
                                          session.total - session.counter_hits, session.counter_open(now))
            impacts = animation.update(dt, now)
            if punch_sound:
                for _ in impacts:
                    sound = (special_hit_sound if special_hit_sound and animation.special_impact_at == animation.last_hit
                             else punch_sound)
                    sound.play()
            music.sync(match.running)
            render(screen, session, animation, now, fonts, arms, preview, frame, mirror, fresh, demo, notice, dodge,
                   guard, defense, match, ready, opponent_evasion, arena=arena, detail_view=detail_view)
            music_label = ("음악 끔 (--mute)" if music.disabled else "음악 사용 불가" if not music.available else
                           f"N: 음악 {'ON' if music.enabled else 'OFF'}  [ / ]: 음량 {round(music.volume * 100)}%")
            base.text(screen, fonts[2], music_label, (710, 650) if detail_view else (710, 610),
                      CYAN if music.enabled and music.available else MUTED)
            if match_result_visible(match, animation, now):
                draw_match_result(game_surface(screen), fonts, match.result, session, defense)
            display.present()
            if (args.self_test and (now - started >= 45 or match_result_visible(match, animation, now))
                    or args.duration and now - started >= args.duration):
                running = False
    finally:
        if worker:
            worker.stop_event.set()
            if worker.ident is not None:
                worker.join(timeout=3)
        music.close()
        pygame.quit()
    summary = {"mode": "keyboard" if demo else "camera", "hits": session.hits, "returns": session.returns,
               "techniques": session.by_kind,
               "counter_hits": session.counter_hits, "opponent_evades": session.opponent_evades,
               "special_uses": session.special.uses, "special_charge": session.special.charge,
               "revivals": int(session.groggy.used),
               "player_revivals": int(session.player_revival.used),
               "opponent_hp": session.opponent_hp, "opponent_ko": session.opponent_defeated,
               "match_result": asdict(match.result) if match.result else None,
               "total": session.total, "dodges": dodge.counts,
               "motions": dodge.motions,
               "defense": {"hp": defense.hp, "blocks": defense.blocks, "evades": defense.evades, "hits": defense.hits}}
    if worker:
        summary["camera"] = worker.summary()
    print(json.dumps(summary), flush=True)
    if args.self_test and (session.total != 13 or session.returns != session.hits or not session.groggy.used
                          or session.counter_hits != 1 or session.opponent_evades < 1
                          or self_test_mid_hp != 50 or not session.opponent_defeated or defense.armed
                          or match.result is None or (match.result.outcome, match.result.reason) != ("won", "ko")
                          or dodge.motions["weave_right_to_left"] != 1
                          or self_test_results != [("jab", "blocked", False, False), ("cross", "dodged", False, False),
                                                   ("hook", "hit", True, False), ("uppercut", "dodged", False, True)]
                          or (defense.hp, defense.blocks, defense.evades, defense.hits) != (90, 1, 2, 1)):
        raise RuntimeError("키보드 전체 흐름 검사 실패")
    return 1 if worker and (worker.error or worker.is_alive()) else 0


def main():
    parser = argparse.ArgumentParser(description="Over the shoulder boxing: right jab, left cross")
    parser.add_argument("--demo", action="store_true", help="Keyboard only; no camera or models")
    parser.add_argument("--self-test", action="store_true", help="Scripted keyboard and rendering smoke test")
    parser.add_argument("--duration", type=float)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--backend", choices=("auto", "dshow", "msmf"), default="auto")
    parser.add_argument("--fist-threshold", type=float, default=.5)
    parser.add_argument("--diagnostics", action="store_true")
    parser.add_argument("--no-mirror", action="store_true")
    parser.add_argument("--mute", action="store_true")
    args = parser.parse_args()
    if (args.camera < 0 or not 0 < args.fist_threshold <= 1 or
            args.duration is not None and (not math.isfinite(args.duration) or args.duration <= 0)):
        parser.error("invalid camera, fist threshold or duration")
    if sys.version_info[:2] != (3, 12):
        parser.error("프로젝트의 .venv Python 3.12로 실행하세요.")
    try:
        return run(args)
    except KeyboardInterrupt:
        return 130
    except Exception as error:
        print(f"SANDBAG_ERROR: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
