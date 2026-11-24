r"""사우스포 샌드백. 실행: .\.venv\Scripts\python.exe .\play_sandbag.py"""

import argparse
from array import array
import json
import math
import os
from pathlib import Path
import queue
import random
import sys
import time

import check_punches as tracking
from sandbag_session import KeyboardInput, SandbagSession
from dodge_detector import DodgeDetector
from dodge_practice import DodgePractice
from guard_detector import GuardStatus
from defense_practice import DefensePractice

pygame, base = tracking.pygame, tracking.base
BG, PANEL, INK = (12, 18, 29), (22, 32, 48), (235, 241, 249)
MUTED, CYAN, PINK = (137, 157, 179), (68, 222, 219), (255, 113, 148)
SIDE_COLORS = {"left": CYAN, "right": PINK}


class BagAnimation:
    def __init__(self):
        self.angle = self.velocity = 0.0
        self.last_hit = -10.0
        self.side = "right"
        self.particles = []

    def hit(self, side, now):
        self.side, self.last_hit = side, now
        self.velocity += 85 if side == "right" else -105
        rng = random.Random(int(now * 1000))
        for _ in range(18):
            angle, speed = rng.uniform(0, math.tau), rng.uniform(60, 210)
            self.particles.append([344.0, 362.0, math.cos(angle) * speed, math.sin(angle) * speed, .38])

    def update(self, dt):
        self.velocity += -38 * self.angle * dt
        self.velocity *= math.exp(-3.8 * dt)
        self.angle = max(-22, min(22, self.angle + self.velocity * dt))
        remaining = []
        for particle in self.particles:
            particle[0] += particle[2] * dt
            particle[1] += particle[3] * dt
            particle[3] += 160 * dt
            particle[4] -= dt
            if particle[4] > 0:
                remaining.append(particle)
        self.particles = remaining


def make_sound(mute):
    if mute:
        return None
    try:
        pygame.mixer.init(frequency=22050, size=-16, channels=1, buffer=512)
        rng = random.Random(7)
        samples = array("h", (int(6500 * math.exp(-32 * index / 22050) * (
            .65 * math.sin(math.tau * 105 * index / 22050) + .35 * rng.uniform(-1, 1)))
            for index in range(3000)))
        return pygame.mixer.Sound(buffer=samples)
    except pygame.error:
        return None  # 출력 장치가 없어도 게임은 실행한다.


def card(screen, rect, title, value, fonts, color=INK):
    pygame.draw.rect(screen, PANEL, rect, border_radius=12)
    base.text(screen, fonts[2], title, (rect.x + 16, rect.y + 11), MUTED)
    base.text(screen, fonts[0], str(value), (rect.x + 16, rect.y + 32), color)


def draw_practice_cue(screen, now, fonts, dodge, practice):
    cue_rect = pygame.Rect(44, 174, 610, 51)
    pygame.draw.rect(screen, BG, cue_rect, border_radius=9)
    if practice.phase == "CUE":
        cue = (("왼쪽으로 숙였다 올라오기" if practice.side == "left" else "오른쪽으로 숙였다 올라오기")
               if practice.kind == "duck" else
               "위빙: 왼쪽 → 아래 → 오른쪽" if practice.side == "right" else "위빙: 오른쪽 → 아래 → 왼쪽")
        base.text(screen, fonts[0], cue, (62, 180), CYAN)
        remaining = max(0, (practice.deadline - now) / practice.response_seconds)
        pygame.draw.rect(screen, CYAN, (46, 221, int(606 * min(1, remaining)), 3))
    elif practice.phase == "RESULT":
        base.text(screen, fonts[0], practice.last_message, (62, 180), CYAN if practice.last_message in ("DUCK!", "WEAVE!") else PINK)
    else:
        message = ("가드에서 머리를 잠시 멈춰 보정하세요" if dodge.state == "CALIBRATING" else
                   "숙임 중: 올라오면 더킹·위빙을 구분합니다" if dodge.state == "LOW" else
                   "머리를 올려 다음 동작을 준비하세요" if dodge.state != "READY" else
                   "더킹: 좌우 숙임 / 위빙: 아래를 지나 반대쪽 상승")
        base.text(screen, fonts[2], message, (61, 189), MUTED)


def draw_defense_cue(screen, now, fonts, guard, defense):
    pygame.draw.rect(screen, BG, (44, 174, 610, 51), border_radius=9)
    color = CYAN
    if defense.phase == "OVER":
        message, color = "체력 0 · R 키로 방어 연습 재시작", PINK
    elif defense.phase == "WINDUP":
        message, color = "상대 공격! 가드를 올려 막으세요", PINK
    elif defense.phase == "RESULT" and defense.last_result:
        message = "BLOCKED!  피해 0" if defense.last_result.blocked else "HIT!  피해 10"
        color = CYAN if defense.last_result.blocked else PINK
    elif not guard.tracked:
        message = "머리와 양쪽 어깨를 화면에 보여주세요"
    elif not defense.armed:
        message = "양손을 얼굴 옆으로 올리면 방어 연습 시작"
    else:
        message = "가드를 유지하며 다음 공격을 기다리세요"
    base.text(screen, fonts[1], message, (61, 186), color)
    if defense.phase == "WINDUP":
        progress = max(0, min(1, 1 - (defense.impact_at - now) / defense.windup))
        pygame.draw.rect(screen, PINK, (46, 221, round(606 * progress), 3))


def draw_stage(screen, animation, now, fonts, demo, dodge, practice, guard, defense):
    stage = pygame.Rect(24, 120, 650, 508)
    pygame.draw.rect(screen, PANEL, stage, border_radius=18)
    for offset in range(0, 650, 50):
        pygame.draw.line(screen, (26, 38, 55), (24 + offset, 220), (24 + offset, 600))
    for y in range(220, 610, 50):
        pygame.draw.line(screen, (26, 38, 55), (24, y), (674, y))
    base.text(screen, fonts[1], "GUARD TRAINING" if defense.enabled else "DODGE TRAINING", (44, 139), INK)
    base.text(screen, fonts[2], "키보드 데모" if demo else "오른손 JAB / 왼손 CROSS", (445, 143), CYAN)
    pygame.draw.ellipse(screen, (10, 17, 28), (174, 543, 340, 45))
    pygame.draw.ellipse(screen, (45, 64, 83), (184, 548, 320, 30), width=1)
    pygame.draw.line(screen, (88, 108, 128), (263, 180), (425, 180), 6)
    radians = math.radians(animation.angle)
    center = (344 + math.sin(radians) * 190, 180 + math.cos(radians) * 190)
    top = (344 + math.sin(radians) * 62, 180 + math.cos(radians) * 62)
    for offset in (-38, 38):
        pygame.draw.line(screen, (159, 174, 185), (344 + offset, 183), (top[0] + offset, top[1] + 10), 3)
    bag = pygame.Surface((174, 272), pygame.SRCALPHA)
    age = now - animation.last_hit
    color = (205, 67, 91) if age >= .12 else (248, 157, 170)
    pygame.draw.rect(bag, (11, 19, 28), (8, 8, 166, 264), border_radius=37)
    pygame.draw.rect(bag, color, (0, 0, 166, 264), border_radius=35)
    pygame.draw.rect(bag, (161, 44, 68), (118, 19, 34, 226), border_radius=14)
    pygame.draw.line(bag, (246, 116, 134), (19, 40), (19, 219), 3)
    for y in (42, 206):
        pygame.draw.rect(bag, (28, 37, 51), (1, y, 164, 26))
    pygame.draw.rect(bag, (239, 225, 214), (46, 99, 77, 63), border_radius=7)
    base.text(bag, fonts[1], "SF", (71, 116), (43, 45, 52))
    rotated = pygame.transform.rotate(bag, animation.angle)
    screen.blit(rotated, rotated.get_rect(center=(round(center[0]), round(center[1]))))
    for x, y, vx, vy, life in animation.particles:
        pygame.draw.line(screen, SIDE_COLORS[animation.side], (x, y), (x - vx * .025, y - vy * .025), max(1, round(life * 7)))
    if 0 <= age < .65:
        label = "JAB!" if animation.side == "right" else "CROSS!"
        base.text(screen, fonts[3], label, (54, 260 - int(age * 16)), SIDE_COLORS[animation.side])
    if dodge.last_event and 0 <= now - dodge.last_event.timestamp < .8:
        base.text(screen, fonts[0], "DUCK!" if dodge.last_event.kind == "duck" else "WEAVE!", (475, 260), CYAN)
    if defense.enabled and defense.phase == "WINDUP":
        progress = max(0, min(1, 1 - (defense.impact_at - now) / defense.windup))
        radius = round(26 + 56 * progress)
        x, y = 344 + round(55 * (1 - progress)), 300 + round(90 * progress)
        pygame.draw.circle(screen, (111, 33, 56), (x + 7, y + 9), radius)
        pygame.draw.circle(screen, PINK, (x, y), radius)
        pygame.draw.circle(screen, (255, 163, 181), (x - radius // 4, y - radius // 4), max(4, radius // 3))
        pygame.draw.rect(screen, (41, 47, 65), (x - radius // 2, y + radius // 2, radius, 22), border_radius=5)
    pygame.draw.rect(screen, BG, (44, 556, 610, 27), border_radius=6)
    pygame.draw.rect(screen, CYAN, (46, 558, round(606 * defense.hp / 100), 23), border_radius=5)
    base.text(screen, fonts[2], f"HP {defense.hp} / 100    막기 {defense.blocks}    피격 {defense.hits}", (58, 560), BG if defense.hp > 50 else INK)
    status = "GUARD ON" if guard.active else "GUARD OPEN" if guard.tracked else "TRACKING WAIT"
    base.text(screen, fonts[2], status, (44, 598), CYAN if guard.active else PINK)
    base.text(screen, fonts[2], "가드 연습: 가드하면 피해 0 / 풀면 피해 10" if defense.enabled else
              "회피 연습: 더킹·위빙의 종류와 방향을 맞추세요", (225, 598), MUTED)
    if defense.enabled:
        draw_defense_cue(screen, now, fonts, guard, defense)
    else:
        draw_practice_cue(screen, now, fonts, dodge, practice)


def draw_dodge_status(screen, dodge, fonts):
    pygame.draw.rect(screen, PANEL, (696, 552, 380, 76), border_radius=12)
    m = dodge.motions
    ducks = m.get('duck_left', 0) + m.get('duck_right', 0)
    weaves = m.get('weave_left_to_right', 0) + m.get('weave_right_to_left', 0)
    base.text(screen, fonts[2], f"더킹 {ducks}   위빙 {weaves}", (710, 560), CYAN)
    state = ("머리 보정 중" if dodge.state == "CALIBRATING" else "추적 대기" if not dodge.tracked else
             "숙임 중" if dodge.active else "회피 준비" if dodge.state == "READY" else "자세 복귀")
    base.text(screen, fonts[2], state, (966, 560), INK)
    hint = ("편한 가드에서 머리를 1초 유지" if dodge.state == "CALIBRATING" else
            f"더킹 L{m.get('duck_left', 0)} R{m.get('duck_right', 0)} | 위빙 L→R {m.get('weave_left_to_right', 0)} R→L {m.get('weave_right_to_left', 0)}")
    base.text(screen, fonts[2], hint, (710, 585), MUTED)
    pygame.draw.rect(screen, BG, (710, 612, 352, 5), border_radius=2)
    if dodge.state == "CALIBRATING":
        pygame.draw.rect(screen, CYAN, (710, 612, round(352 * dodge.calibration), 5), border_radius=2)
    else:
        pygame.draw.rect(screen, (47, 87, 87), (855, 610, 62, 9), border_radius=3)
        x = 886 - round(max(-.45, min(.45, dodge.offset)) / .45 * 174)
        pygame.draw.circle(screen, PINK if dodge.active else CYAN if dodge.tracked else MUTED, (x, 614), 5)


def draw_status(screen, side, status, y, fonts):
    rect = pygame.Rect(696, y, 380, 91)
    color = SIDE_COLORS[side]
    pygame.draw.rect(screen, PANEL, rect, border_radius=12)
    base.text(screen, fonts[1], tracking.PUNCH_LABELS[side], (710, y + 10), color)
    base.text(screen, fonts[2], tracking.STATE_TEXT[status.state], (919, y + 12),
              CYAN if status.state == "READY" else INK)
    if status.state == "CALIBRATING":
        hint, progress = "주먹을 쥐고 가드에서 1초 유지", status.calibration
    elif status.state == "NEEDS_EXTENSION":
        hint, progress = f"[{1 if side == 'left' else 2}] 누르고 이 팔을 뻗어 유지", 0
    elif status.state == "CAPTURING_EXTENSION":
        hint, progress = "보정 중: 뻗은 자세를 유지하세요", status.capture_progress
    elif status.state in ("EXTENDED", "RETURNING", "WAIT_GUARD"):
        hint, progress = "처음 가드로 회수해 다음 공격 준비", status.progress
    else:
        hint, progress = "주먹을 앞으로 뻗어 샌드백 타격", status.progress
    base.text(screen, fonts[2], hint, (710, y + 39), MUTED)
    pygame.draw.rect(screen, BG, (710, y + 72, 352, 5), border_radius=2)
    pygame.draw.rect(screen, color, (710, y + 72, int(352 * max(0, min(1, progress))), 5), border_radius=2)


class CameraPreview:
    def __init__(self):
        self.sequence, self.mirror, self.surface = -1, None, None
        self.rect = pygame.Rect(696, 120, 380, 214)

    def draw(self, screen, frame, mirror, fresh, fonts, demo):
        pygame.draw.rect(screen, PANEL, self.rect, border_radius=12)
        if frame is not None:
            if self.sequence != frame.sequence or self.mirror != mirror:
                height, width = frame.rgb.shape[:2]
                surface = pygame.image.frombuffer(frame.rgb.tobytes(), (width, height), "RGB").convert()
                if mirror:
                    surface = pygame.transform.flip(surface, True, False)
                scale = min(self.rect.width / width, self.rect.height / height)
                self.surface = pygame.transform.smoothscale(surface, (int(width * scale), int(height * scale)))
                self.sequence, self.mirror = frame.sequence, mirror
            target = self.surface.get_rect(center=self.rect.center)
            screen.blit(self.surface, target)
            if fresh:
                if frame.pose:
                    base.draw_skeleton(screen, frame.pose, target, mirror)
                tracking.draw_hands(screen, frame.hands, target, mirror)
            pygame.draw.rect(screen, BG, (704, 126, 162, 25), border_radius=6)
            base.text(screen, fonts[2], f"CAM {frame.fps:.1f} FPS", (712, 129), CYAN)
        else:
            title = "KEYBOARD DEMO" if demo else "카메라 준비 중…"
            base.text(screen, fonts[0], title, (718, 164), CYAN)
            if demo:
                base.text(screen, fonts[1], "J: 오른손 잽 / F: 왼손 크로스", (718, 213), MUTED)
                base.text(screen, fonts[1], "누르면 뻗기 · 놓으면 회수", (718, 244), MUTED)
                base.text(screen, fonts[1], "A/D: 더킹  Q/E: 양방향 위빙", (718, 275), CYAN)
            else:
                base.wrapped_text(screen, fonts[1], "양쪽 어깨와 주먹이 화면에 들어오게 서세요.", 718, 213, 335, MUTED)


def render(screen, session, animation, now, fonts, arms, preview, frame, mirror, fresh, demo, notice, dodge, practice, guard, defense):
    screen.fill(BG)
    base.text(screen, fonts[0], "SHADOW FIGHTER", (24, 23), INK)
    base.text(screen, fonts[2], "가드 + 더킹·위빙 · SOUTHPAW", (26, 63), CYAN)
    card(screen, pygame.Rect(430, 18, 194, 80), "TOTAL HITS", f"{session.total:03d}", fonts)
    card(screen, pygame.Rect(636, 18, 214, 80), "오른손 · JAB", session.hits["right"], fonts, PINK)
    card(screen, pygame.Rect(862, 18, 214, 80), "왼손 · CROSS", session.hits["left"], fonts, CYAN)
    draw_stage(screen, animation, now, fonts, demo, dodge, practice, guard, defense)
    preview.draw(screen, frame, mirror, fresh, fonts, demo)
    draw_status(screen, "right", arms["right"], 348, fonts)
    draw_status(screen, "left", arms["left"], 451, fonts)
    draw_dodge_status(screen, dodge, fonts)
    base.text(screen, fonts[2], f"회피 연습 성공 {practice.successes} / 놓침 {practice.misses}", (353, 675), MUTED)
    if notice:
        base.wrapped_text(screen, fonts[2], notice, 710, 292, 350, PINK)
    controls = "G: 가드  J/F: 펀치  A/D: 더킹  Q/E: 위빙  T: 가드/회피 연습  R: 재시작" if demo else "1/2: 양손 보정  B: 머리 재보정  C: 초기화  M: 거울  T: 가드/회피 연습  R: 체력 초기화"
    base.text(screen, fonts[2], controls, (26, 650), INK)
    base.text(screen, fonts[2], "ESC: 종료  |  촬영 영상 저장 없음", (26, 675), MUTED)


def run(args):
    worker = None
    if args.self_test:
        os.environ["SDL_VIDEODRIVER"] = "dummy"
    pygame.display.init()
    pygame.font.init()
    screen = pygame.display.set_mode((1100, 700))
    pygame.display.set_caption("Shadow Fighter | Southpaw Sandbag")
    fonts = base.fonts()
    font_path = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / "malgun.ttf"
    fonts.append(pygame.font.Font(str(font_path) if font_path.exists() else None, 48))
    clock, started = pygame.time.Clock(), time.perf_counter()
    demo = args.demo or args.self_test
    keyboard = KeyboardInput(started) if demo else None
    session, animation, preview = SandbagSession(), BagAnimation(), CameraPreview()
    empty_dodge = DodgeDetector().snapshot()
    practice = DodgePractice()
    defense = DefensePractice()
    guard = GuardStatus(started, False)
    mirror, awaiting_reset, running = not args.no_mirror, False, True
    sound = make_sound(args.mute or args.self_test)
    try:
        if not demo:
            worker = tracking.PunchWorker(base.model_bytes(), tracking.gesture_model_bytes(), args, publish_events=True)
            empty_arms = worker.detector.snapshot()
            worker.start()
        while running:
            dt = min(clock.tick(60) / 1000, .05)
            now = time.perf_counter()
            for event in pygame.event.get():
                if event.type == pygame.QUIT or event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_m:
                        mirror = not mirror
                    elif event.key == pygame.K_t:
                        defense.toggle()
                        practice = DodgePractice()
                    elif worker and event.key == pygame.K_c:
                        worker.reset_event.set()
                        awaiting_reset = True
                        session, animation = SandbagSession(), BagAnimation()
                        practice = DodgePractice()
                        defense = DefensePractice()
                    elif worker and event.key == pygame.K_b:
                        worker.dodge_reset_event.set()
                        practice = DodgePractice()
                    elif worker and event.key in (pygame.K_1, pygame.K_KP1):
                        worker.reference_requests.put("left")
                    elif worker and event.key in (pygame.K_2, pygame.K_KP2):
                        worker.reference_requests.put("right")
                    elif demo and event.key == pygame.K_r:
                        keyboard = KeyboardInput(now)
                        session, animation = SandbagSession(), BagAnimation()
                        practice = DodgePractice()
                        defense = DefensePractice()
                    elif worker and event.key == pygame.K_r:
                        enabled = defense.enabled
                        defense = DefensePractice()
                        defense.enabled = enabled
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
                        session, animation = SandbagSession(), BagAnimation()
                        practice = DodgePractice()
                        defense = DefensePractice()
                        awaiting_reset = False
                    elif kind == "dodge_reset":
                        dodge_events.clear()
                        practice = DodgePractice()
                    elif kind == "guard" and not awaiting_reset:
                        defense.observe(payload)
                    elif kind == "dodge" and not awaiting_reset and fresh and now - payload.timestamp <= .5:
                        dodge_events.append(payload)
                    elif kind == "punch" and not awaiting_reset and fresh and now - payload.timestamp <= .5:
                        events.append(payload)
                if error:
                    notice = error
                elif not fresh and frame:
                    notice = "영상 지연: 타격 대기 중"
                elif awaiting_reset:
                    notice = "초기화 중…"
                arms = frame.arms if frame else empty_arms
                dodge = frame.dodge if frame and frame.dodge else empty_dodge
                guard = frame.guard if fresh and frame.guard else GuardStatus(now, False)
            else:
                held = pygame.key.get_pressed()
                if args.self_test:
                    elapsed = now - started
                    keys = {"right": .1 <= elapsed < .45, "left": .8 <= elapsed < 1.15}
                else:
                    keys = {"right": held[pygame.K_j], "left": held[pygame.K_f]}
                events = keyboard.update(now, dt, keys)
                arms = keyboard.detector.snapshot()
                dodge_keys = ({"left": 1.25 <= elapsed < 1.6, "right": 2 <= elapsed < 2.35,
                               "weave_left": 3.05 <= elapsed < 3.15, "weave_right": 5.05 <= elapsed < 5.15}
                              if args.self_test else {"left": held[pygame.K_a], "right": held[pygame.K_d],
                                                     "weave_left": held[pygame.K_q], "weave_right": held[pygame.K_e]})
                dodge_events = keyboard.update_dodge(now, dt, dodge_keys)
                dodge = keyboard.dodge_detector.snapshot()
                guarding = (elapsed < 5 if args.self_test else held[pygame.K_g]) and not any(p > .2 for p in keyboard.progress.values())
                guard = GuardStatus(now, True, bool(guarding), bool(guarding))
                defense.observe(guard)
            for event in events:
                if session.consume(event):
                    animation.hit(event.side, now)
                    if sound:
                        sound.play()
                    print(json.dumps({"hit": tracking.PUNCH_TYPES[event.side], "cycle": event.cycle,
                                      "total": session.total}), flush=True)
            for event in dodge_events:
                success = practice.accept(event)
                print(json.dumps({"dodge": event.side, "kind": event.kind, "start_side": event.start_side,
                                  "cycle": event.cycle, "practice_success": success}), flush=True)
            practice.update(now, not defense.enabled and fresh and dodge.tracked and not awaiting_reset, dodge.state == "READY")
            result = defense.update(now)
            if result:
                print(json.dumps({"defense": "blocked" if result.blocked else "hit", "attack": result.attack,
                                  "damage": result.damage, "hp": result.hp}), flush=True)
            animation.update(dt)
            render(screen, session, animation, now, fonts, arms, preview, frame, mirror, fresh, demo, notice, dodge, practice, guard, defense)
            pygame.display.flip()
            if args.self_test and now - started >= 10.5 or args.duration and now - started >= args.duration:
                running = False
    finally:
        if worker:
            worker.stop_event.set()
            if worker.ident is not None:
                worker.join(timeout=3)
        pygame.quit()
    summary = {"mode": "keyboard" if demo else "camera", "hits": session.hits, "returns": session.returns,
               "total": session.total, "dodges": dodge.counts,
               "motions": dodge.motions,
               "defense": {"hp": defense.hp, "blocks": defense.blocks, "hits": defense.hits},
               "practice": {"successes": practice.successes, "misses": practice.misses}}
    if worker:
        summary["camera"] = worker.summary()
    print(json.dumps(summary), flush=True)
    if args.self_test and (session.hits != {"left": 1, "right": 1} or session.returns != {"left": 1, "right": 1}
                          or dodge.motions != {"duck_left": 1, "duck_right": 1, "weave_left_to_right": 1, "weave_right_to_left": 1}
                          or (defense.hp, defense.blocks, defense.hits) != (90, 1, 1)):
        raise RuntimeError("키보드 전체 흐름 검사 실패")
    return 1 if worker and (worker.error or worker.is_alive()) else 0


def main():
    parser = argparse.ArgumentParser(description="Southpaw sandbag: right jab, left cross")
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
