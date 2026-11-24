r"""1인칭 복서 대련. 실행: .\.venv\Scripts\python.exe .\play_sandbag.py"""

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
from guard_detector import GuardStatus
from defense_practice import DefensePractice, defense_sample
from punch_delivery import PunchDelivery, dispatch_punch
from boxing_scene import BoxingAnimation, draw_boxing_scene
from game_audio import BackgroundMusic

pygame, base = tracking.pygame, tracking.base
BG, PANEL, INK = (12, 18, 29), (22, 32, 48), (235, 241, 249)
MUTED, CYAN, PINK = (137, 157, 179), (68, 222, 219), (255, 113, 148)
SIDE_COLORS = {"left": CYAN, "right": PINK}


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


def draw_defense_cue(screen, now, fonts, guard, defense, started, ready):
    pygame.draw.rect(screen, BG, (44, 174, 610, 51), border_radius=9)
    color = CYAN
    if not started:
        message = "SPACE: 시작 · 가드하거나 좌우로 피하세요" if ready else "가드에서 머리 보정 후 1·2키로 양손 보정"
    elif defense.phase == "OVER":
        message, color = "체력 0 · R 키로 재시작", PINK
    elif defense.phase == "WINDUP":
        attack = "잽" if defense.attack_kind == "jab" else "크로스"
        direction = "← 왼쪽" if defense.required_evade_side == "left" else "오른쪽 →"
        message, color = f"상대 {attack}! {direction} 회피 / 중앙에서는 가드", PINK
    elif defense.phase == "RESULT" and defense.last_result:
        message = ("DODGED!  피해 0" if defense.last_result.evaded else
                   "BLOCKED!  피해 0" if defense.last_result.blocked else
                   "WRONG WAY! 반대 방향 · 피해 10" if defense.last_result.wrong_direction else "HIT!  피해 10")
        color = CYAN if defense.last_result.damage == 0 else PINK
    elif not guard.tracked:
        message = "머리와 양쪽 어깨를 화면에 보여주세요"
    elif not defense.armed:
        message = "SPACE로 시작하세요"
    else:
        message = "다음 공격을 가드 또는 회피로 대응하세요"
    base.text(screen, fonts[1], message, (61, 186), color)
    if defense.phase == "WINDUP":
        progress = max(0, min(1, 1 - (defense.impact_at - now) / defense.windup))
        pygame.draw.rect(screen, PINK, (46, 221, round(606 * progress), 3))


def draw_stage(screen, animation, now, fonts, demo, dodge, guard, defense, started, ready, arms):
    stage = pygame.Rect(24, 120, 650, 508)
    pygame.draw.rect(screen, PANEL, stage, border_radius=18)
    base.text(screen, fonts[1], "FIRST PERSON · SPARRING", (44, 139), INK)
    base.text(screen, fonts[2], "키보드 데모" if demo else "양손 직선 · 훅 · 어퍼", (445, 143), CYAN)
    draw_boxing_scene(screen, animation, now, arms, dodge, guard, defense)
    age = now - animation.last_hit
    if 0 <= age < .65:
        label = ("JAB!" if animation.side == "right" else "CROSS!") if animation.kind == "straight" else (
            f"{'L' if animation.side == 'left' else 'R'} HOOK!" if animation.kind == "hook" else
            f"{'L' if animation.side == 'left' else 'R'} UPPER!")
        base.text(screen, fonts[3], label, (54, 260 - int(age * 16)), SIDE_COLORS[animation.side])
    if dodge.weaving:
        label = "WEAVING →" if dodge.weave_origin == "left" else "← WEAVING"
        base.text(screen, fonts[1], label, (460, 260), CYAN)
    elif dodge.last_event and 0 <= now - dodge.last_event.timestamp < .8:
        event = dodge.last_event
        label = ("WEAVE L>R" if event.start_side == "left" else "WEAVE R>L") if event.kind == "weave" else (
            "MOVE LEFT" if event.side == "left" else "MOVE RIGHT")
        base.text(screen, fonts[1], label, (460, 260), CYAN)
    pygame.draw.rect(screen, BG, (44, 556, 610, 27), border_radius=6)
    pygame.draw.rect(screen, CYAN, (46, 558, round(606 * defense.hp / 100), 23), border_radius=5)
    base.text(screen, fonts[2], f"HP {defense.hp} / 100   회피 {defense.evades}   막기 {defense.blocks}   피격 {defense.hits}", (58, 560), BG if defense.hp > 50 else INK)
    sample = defense_sample(guard, dodge)
    status = "회피 중 가드 무효" if sample.evading else "GUARD ON" if guard.active else "GUARD OPEN" if guard.tracked else "TRACKING WAIT"
    base.text(screen, fonts[2], status, (44, 598), CYAN if guard.active and not sample.evading else PINK)
    action = ("← 왼쪽 회피" if sample.evade_side == "left" else "오른쪽 회피 →") if sample.evading else "회피 대기"
    base.text(screen, fonts[2], action, (210, 598), CYAN if sample.evading else MUTED)
    base.text(screen, fonts[2], "주먹과 같은 화면 방향으로 회피", (350, 598), MUTED)
    draw_defense_cue(screen, now, fonts, guard, defense, started, ready)


def draw_dodge_status(screen, dodge, fonts):
    pygame.draw.rect(screen, PANEL, (696, 552, 380, 76), border_radius=12)
    base.text(screen, fonts[2], f"좌우 회피  L {dodge.counts['left']} / R {dodge.counts['right']}", (710, 560), CYAN)
    state = ("머리 보정 중" if dodge.state == "CALIBRATING" else "추적 대기" if not dodge.tracked else "위빙 중" if dodge.weaving else
             "회피 구간" if dodge.active else "중앙 구간")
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
    pygame.draw.rect(screen, PANEL, rect, border_radius=12)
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
    overlay = pygame.Surface(target.size, pygame.SRCALPHA)
    pygame.draw.rect(overlay, (52, 205, 153, 45), (0, 0, left, target.height))
    pygame.draw.rect(overlay, (90, 100, 119, 45), (left, 0, right - left, target.height))
    pygame.draw.rect(overlay, (52, 205, 153, 45), (right, 0, target.width - right, target.height))
    if dodge.weaving:
        low_y = round((dodge.anchor_y + dodge.weave_threshold * dodge.shoulder_width) * target.height / height)
        low_y = max(0, min(target.height, low_y))
        pygame.draw.rect(overlay, (52, 205, 153, 65), (left, low_y, right - left, target.height - low_y))
        base.text(overlay, fonts[2], "위빙 연결 중", (10, target.height - 25), CYAN)
    for x in (left, right):
        pygame.draw.line(overlay, (68, 222, 219, 200), (x, 0), (x, target.height), 2)
    labels = ((0, left, "회피"), (left, right, "중앙"), (right, target.width, "회피"))
    for start, end, label in labels:
        label_width = fonts[2].size(label)[0]
        if end - start >= label_width + 6:
            base.text(overlay, fonts[2], label, ((start + end - label_width) // 2, 35), INK)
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
                base.text(screen, fonts[2], "G 가드 · A/D 좌우 · S 숙이기", (718, 296), CYAN)
            else:
                base.wrapped_text(screen, fonts[1], "양쪽 어깨와 주먹이 화면에 들어오게 서세요.", 718, 213, 335, MUTED)


def render(screen, session, animation, now, fonts, arms, preview, frame, mirror, fresh, demo, notice, dodge, guard, defense, started, ready):
    screen.fill(BG)
    base.text(screen, fonts[0], "SHADOW FIGHTER", (24, 23), INK)
    base.text(screen, fonts[2], "통합 공격·방어 · SOUTHPAW", (26, 63), CYAN)
    card(screen, pygame.Rect(430, 18, 194, 80), "TOTAL HITS", f"{session.total:03d}", fonts)
    for side, x, title in (("right", 636, "오른손 잽 / 훅 / 어퍼"), ("left", 862, "왼손 크로스 / 훅 / 어퍼")):
        counts = session.by_kind[side]
        value = f"{counts['straight']} / {counts['hook']} / {counts['uppercut']}"
        card(screen, pygame.Rect(x, 18, 214, 80), title, value, fonts, SIDE_COLORS[side])
    draw_stage(screen, animation, now, fonts, demo, dodge, guard, defense, started, ready, arms)
    preview.draw(screen, frame, mirror, fresh, fonts, demo)
    draw_status(screen, "right", arms["right"], 348, fonts, session.hits["right"])
    draw_status(screen, "left", arms["left"], 451, fonts, session.hits["left"])
    draw_dodge_status(screen, dodge, fonts)
    base.text(screen, fonts[2], "SPACE: 시작  |  R: 재시작", (365, 675), MUTED)
    if notice:
        base.wrapped_text(screen, fonts[2], notice, 710, 292, 350, PINK)
    controls = "F/J 직선  H/K 훅  U/I 어퍼  G 가드  A/D+S 회피" if demo else "1/2: 양손 보정  B: 머리 재보정  C: 전체 초기화  M: 거울 보기"
    base.text(screen, fonts[2], controls, (26, 650), INK)
    base.text(screen, fonts[2], "ESC: 종료  |  촬영 영상 저장 없음", (26, 675), MUTED)


def run(args):
    worker = None
    if args.self_test:
        os.environ["SDL_VIDEODRIVER"] = "dummy"
    pygame.display.init()
    pygame.font.init()
    screen = pygame.display.set_mode((1100, 700))
    pygame.display.set_caption("Shadow Fighter | First Person Boxing")
    fonts = base.fonts()
    font_path = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / "malgun.ttf"
    fonts.append(pygame.font.Font(str(font_path) if font_path.exists() else None, 48))
    clock, started = pygame.time.Clock(), time.perf_counter()
    demo = args.demo or args.self_test
    keyboard = KeyboardInput(started) if demo else None
    session, animation, preview = SandbagSession(), BoxingAnimation(), CameraPreview()
    empty_dodge = DodgeDetector().snapshot()
    defense = DefensePractice()
    guard = GuardStatus(started, False)
    combat_started = bool(args.self_test)
    if combat_started:
        defense.start(started)
    mirror, awaiting_reset, running = not args.no_mirror, False, True
    sound = make_sound(args.mute or args.self_test)
    music = BackgroundMusic(disabled=args.mute or args.self_test)
    try:
        if not demo:
            worker = tracking.PunchWorker(base.model_bytes(), tracking.gesture_model_bytes(), args, publish_events=True)
            empty_arms = worker.detector.snapshot()
            worker.start()
        while running:
            dt = min(clock.tick(60) / 1000, .05)
            now = time.perf_counter()
            start_requested = False
            for event in pygame.event.get():
                if event.type == pygame.QUIT or event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_m:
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
                        session, animation = SandbagSession(), BoxingAnimation()
                        defense = DefensePractice()
                        combat_started = False
                    elif worker and event.key == pygame.K_b:
                        worker.dodge_reset_event.set()
                    elif worker and event.key in (pygame.K_1, pygame.K_KP1):
                        worker.reference_requests.put(("left", time.perf_counter()))
                    elif worker and event.key in (pygame.K_2, pygame.K_KP2):
                        worker.reference_requests.put(("right", time.perf_counter()))
                    elif demo and event.key == pygame.K_r:
                        keyboard = KeyboardInput(now)
                        session, animation = SandbagSession(), BoxingAnimation()
                        defense = DefensePractice()
                        combat_started = False
                    elif worker and event.key == pygame.K_r:
                        defense = DefensePractice()
                        session, animation = SandbagSession(), BoxingAnimation()
                        combat_started = False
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
                        combat_started = False
                        awaiting_reset = False
                    elif kind == "dodge_reset":
                        dodge_events.clear()
                        defense.cancel()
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
                else:
                    keys = {"right": held[pygame.K_j], "left": held[pygame.K_f],
                            "left_hook": held[pygame.K_h], "right_hook": held[pygame.K_k],
                            "left_uppercut": held[pygame.K_u], "right_uppercut": held[pygame.K_i]}
                events = [PunchDelivery(event, now) for event in keyboard.update(now, dt, keys)]
                arms = keyboard.detector.snapshot()
                dodge_keys = ({"left": 1.25 <= elapsed < 1.6 or (defense.attack == 2 and defense.phase == "WINDUP"), "right": 2 <= elapsed < 2.35,
                               }
                              if args.self_test else {"left": held[pygame.K_a], "right": held[pygame.K_d], "down": held[pygame.K_s]})
                dodge_events = keyboard.update_dodge(now, dt, dodge_keys)
                dodge = keyboard.dodge_detector.snapshot()
                guarding = (defense.attack <= 1 if args.self_test else held[pygame.K_g]) and not any(p > .2 for p in keyboard.progress.values())
                guard = GuardStatus(now, True, bool(guarding), bool(guarding))
                defense.observe(defense_sample(guard, dodge))
            ready = (fresh and guard.tracked and dodge.tracked and dodge.calibration >= 1
                     and all(arm.reference_ready for arm in arms.values()) and not awaiting_reset)
            if start_requested and not combat_started and ready:
                defense.start(now)
                combat_started = True
            for delivery in events:
                event = delivery.event
                delivered_at = time.perf_counter()
                dispatched = dispatch_punch(session, delivery, delivered_at,
                                            defense.started_at if combat_started else None, defense.hp)
                if dispatched.hit:
                    animation.hit(event.side, now, event.kind)
                    if sound:
                        sound.play()
                    print(json.dumps({"hit": tracking.punch_name(event.side, event.kind), "side": event.side, "cycle": event.cycle,
                                      "total": session.total}), flush=True)
                elif event.phase == "extended":
                    print(json.dumps({"punch_not_applied": tracking.punch_name(event.side, event.kind),
                                      "cycle": event.cycle, "reason": dispatched.reason,
                                      "capture_age": round(delivered_at - event.timestamp, 3),
                                      "queue_age": round(delivered_at - delivery.recognized_at, 3)}), flush=True)
            for event in dodge_events:
                print(json.dumps({"dodge": event.side, "kind": event.kind, "start_side": event.start_side,
                                  "cycle": event.cycle}), flush=True)
            result = defense.update(now) if combat_started else None
            if result:
                print(json.dumps({"defense": result.outcome, "attack": result.attack,
                                  "opponent_punch": defense.attack_kind,
                                  "evade_side": result.evade_side, "required_side": result.required_side,
                                  "wrong_direction": result.wrong_direction,
                                  "damage": result.damage, "hp": result.hp}), flush=True)
            animation.update(dt)
            music.sync(combat_started and defense.hp > 0)
            render(screen, session, animation, now, fonts, arms, preview, frame, mirror, fresh, demo, notice, dodge, guard, defense, combat_started, ready)
            music_label = ("음악 끔 (--mute)" if music.disabled else "음악 사용 불가" if not music.available else
                           f"N: 음악 {'ON' if music.enabled else 'OFF'}  [ / ]: 음량 {round(music.volume * 100)}%")
            base.text(screen, fonts[2], music_label, (710, 650), CYAN if music.enabled and music.available else MUTED)
            pygame.display.flip()
            if args.self_test and now - started >= 12 or args.duration and now - started >= args.duration:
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
               "total": session.total, "dodges": dodge.counts,
               "motions": dodge.motions,
               "defense": {"hp": defense.hp, "blocks": defense.blocks, "evades": defense.evades, "hits": defense.hits}}
    if worker:
        summary["camera"] = worker.summary()
    print(json.dumps(summary), flush=True)
    if args.self_test and (session.hits != {"left": 3, "right": 3} or session.returns != {"left": 3, "right": 3}
                          or session.by_kind != {side: {kind: 1 for kind in ("straight", "hook", "uppercut")} for side in ("left", "right")}
                          or dodge.motions != {"side_left": 2, "side_right": 1,
                                               "weave_left_to_right": 0, "weave_right_to_left": 0}
                          or (defense.hp, defense.blocks, defense.evades, defense.hits) != (90, 1, 1, 1)):
        raise RuntimeError("키보드 전체 흐름 검사 실패")
    return 1 if worker and (worker.error or worker.is_alive()) else 0


def main():
    parser = argparse.ArgumentParser(description="First person boxing: right jab, left cross")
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
