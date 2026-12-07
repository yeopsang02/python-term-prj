r"""양손 주먹 뻗기·회수 실험. 실행: .\.venv\Scripts\python.exe .\check_punches.py"""

import argparse
from collections import deque
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import queue
import ssl
import sys
import tempfile
import threading
import time
import urllib.request

import check_setup as base
from punch_calibration import CURVE_KEYS, PROFILE_PATH, CurveCalibration, load_profiles, save_profiles
from punch_detector import BilateralPunchDetector, PunchConfig, punch_name
from punch_features import ARM_IDS, extract_observations
from dodge_detector import DodgeDetector, head_observation
from guard_detector import GuardStatus, guard_status
from defense_practice import DefenseSample, defense_sample
from punch_delivery import PunchDelivery
from punch_measurement import PUNCH_SECONDS, REPETITIONS, PunchMeasurement

cv2, mp, np, pygame = base.cv2, base.mp, base.np, base.pygame
CURVE_KEY_BINDINGS = dict(zip((pygame.K_3, pygame.K_4, pygame.K_5, pygame.K_6,
                               pygame.K_KP3, pygame.K_KP4, pygame.K_KP5, pygame.K_KP6), CURVE_KEYS * 2))
vision = base.vision
ROOT = Path(__file__).resolve().parent
HAND_MODEL = ROOT / "assets" / "models" / "gesture_recognizer.task"
HAND_URL = "https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task"
HAND_SHA = "97952348cf6a6a4915c2ea1496b4b37ebabc50cbbf80571435643c455f2b0482"
# 사용자의 사우스포 자세: 오른발·오른손이 앞, 왼손이 뒤.
PUNCH_TYPES = {"left": "cross", "right": "jab"}
PUNCH_LABELS = {"left": "왼손 · 크로스", "right": "오른손 · 잽"}


def punch_label(side, kind="straight"):
    return {"jab": "잽", "cross": "크로스", "hook": "훅", "uppercut": "어퍼"}[punch_name(side, kind)]


STATE_TEXT = {
    "CALIBRATING": "가드 보정 중", "WAIT_GUARD": "가드로 복귀",
    "READY": "준비 완료", "EXTENDING": "뻗는 중", "EXTENDED": "공격 인식",
    "RETURNING": "회수 중",
    "NEEDS_EXTENSION": "뻗기 보정 필요",
    "PREPARING_EXTENSION": "보정 준비 중",
    "CAPTURING_EXTENSION": "뻗기 보정 중",
}
HAND_CONNECTIONS = ((0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
                    (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15),
                    (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20))
OVERLAY_HOLD_SECONDS = .18


def gesture_model_bytes(download=False):
    if not HAND_MODEL.exists():
        if not download:
            raise RuntimeError("손 모델이 없습니다. check_punches.py --download-model을 실행하세요.")
        HAND_MODEL.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            context = ssl.create_default_context(cafile=base.certifi.where())
            with urllib.request.urlopen(HAND_URL, timeout=45, context=context) as response:
                content = response.read(16 * 1024 * 1024)
            if hashlib.sha256(content).hexdigest() != HAND_SHA:
                raise RuntimeError("손 모델 다운로드 SHA-256 불일치")
            with tempfile.NamedTemporaryFile(dir=HAND_MODEL.parent, suffix=".part", delete=False) as stream:
                temporary = Path(stream.name)
                stream.write(content)
            temporary.replace(HAND_MODEL)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    content = HAND_MODEL.read_bytes()
    if hashlib.sha256(content).hexdigest() != HAND_SHA:
        raise RuntimeError("손 모델 파일이 지정한 버전과 다릅니다.")
    return content


def create_gesture_recognizer(content):
    options = vision.GestureRecognizerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_buffer=content, delegate=mp.tasks.BaseOptions.Delegate.CPU),
        running_mode=vision.RunningMode.VIDEO, num_hands=2,
        min_hand_detection_confidence=0.5, min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return vision.GestureRecognizer.create_from_options(options)


@dataclass(frozen=True)
class HeldOverlay:
    joints: dict
    hands: dict


class OverlayHistory:
    """실제로 보였던 관절과 손 모양을 화면 표시용으로만 잠깐 기억한다."""

    def __init__(self):
        self.joints = {}
        self.hands = {}

    def update(self, now, pose, hands):
        visible = {i: (pose[i].x, pose[i].y) for i in base.JOINTS
                   if i < len(pose) and base.joint_visible(pose[i])}
        held_joints, held_hands = {}, {}
        for index in base.JOINTS:
            if index in visible:
                self.joints[index] = (now, visible[index])
            elif index in self.joints:
                seen_at, point = self.joints[index]
                if now - seen_at <= OVERLAY_HOLD_SECONDS:
                    held_joints[index] = seen_at, point
                else:
                    del self.joints[index]
        for side, (_, _, wrist_index) in ARM_IDS.items():
            wrist = visible.get(wrist_index)
            if side in hands:
                points = tuple((p.x, p.y) for p in hands[side].landmarks)
                self.hands[side] = now, points, wrist
            elif side in self.hands:
                seen_at, points, previous_wrist = self.hands[side]
                if now - seen_at > OVERLAY_HOLD_SECONDS:
                    del self.hands[side]
                    continue
                if wrist is not None and previous_wrist is not None:
                    dx, dy = wrist[0] - previous_wrist[0], wrist[1] - previous_wrist[1]
                    points = tuple((x + dx, y + dy) for x, y in points)
                held_hands[side] = seen_at, points
        return HeldOverlay(held_joints, held_hands)


@dataclass(frozen=True)
class ExperimentFrame:
    rgb: object
    pose: tuple
    hands: dict
    arms: dict
    captured_at: float
    inference_ms: float
    fps: float
    sequence: int
    dodge: object = None
    guard: GuardStatus | None = None
    defense: DefenseSample | None = None
    held_overlay: HeldOverlay | None = None
    calibration_message: str = ""
    calibration_active: bool = False


class PunchWorker(threading.Thread):
    """두 모델과 상태 머신은 같은 프레임을 순서대로 처리한다."""

    def __init__(self, pose_content, hand_content, args, publish_events=False, profile_path=None,
                 enable_curve_calibration=False):
        super().__init__(name="punch-camera", daemon=True)
        self.pose_content, self.hand_content, self.args = pose_content, hand_content, args
        self.config = PunchConfig(fist_threshold=args.fist_threshold)
        self.profile_path = profile_path
        self.profiles = load_profiles(profile_path) if profile_path else {}
        self.detector = BilateralPunchDetector(self.config)
        self.apply_profiles()
        self.curve_calibration = (CurveCalibration() if enable_curve_calibration
                                  or getattr(args, "calibrate_punches", False) else None)
        self.curve_requests = queue.SimpleQueue()
        self.dodge_detector = DodgeDetector()
        self.dodge_reset_event = threading.Event()
        self.stop_event, self.reset_event = threading.Event(), threading.Event()
        self.reference_requests = queue.SimpleQueue()
        self.publish_events = publish_events
        self.event_queue = queue.SimpleQueue()  # 화면이 최신 프레임만 읽어도 타격 이벤트는 놓치지 않는다.
        self.lock = threading.Lock()
        self.latest, self.error, self.backend = None, "", "준비 중"
        self.frames = 0
        self.guard_metrics = {"tracked_frames": 0, "left_frames": 0, "right_frames": 0, "guard_frames": 0}
        self.metrics = {side: {"valid_frames": 0, "fist_frames": 0, "open_frames": 0, "max_fist_score": 0.0,
                               "angle_min": 180.0, "angle_max": 0.0, "reach_min": 1.0, "reach_max": 0.0}
                        for side in ("left", "right")}

    def snapshot(self):
        with self.lock:
            return self.latest, self.error

    def apply_profiles(self):
        for (side, kind), profile in self.profiles.items():
            self.detector.arms[side].motion.profiles[kind] = profile

    def update_curve_calibration(self, captured, observations):
        calibration = self.curve_calibration
        if calibration is None:
            return ""
        previous_message = calibration.message
        while True:
            try:
                side, kind, requested_at = self.curve_requests.get_nowait()
            except queue.Empty:
                break
            if calibration.start(requested_at, side, kind, self.detector.arms[side]):
                print(json.dumps({"control": "curve_capture_started", "side": side, "punch": kind}), flush=True)
        result = calibration.update(captured, observations)
        if result:
            key, profile = result
            profiles = {**self.profiles, key: profile}
            try:
                save_profiles(self.profile_path, profiles)
            except OSError as error:
                calibration.message = "보정 파일을 저장하지 못했어요. 터미널을 확인하세요."
                print(f"PUNCH_PROFILE_ERROR: {error}", file=sys.stderr, flush=True)
            else:
                self.profiles = profiles
                self.apply_profiles()
                side, kind = key
                hand = "왼손" if side == "left" else "오른손"
                calibration.message = f"{hand} {punch_label(side, kind)} 저장 · 팔꿈치 {profile.angle_min:.0f}–{profile.angle_max:.0f}°"
                print(json.dumps({"control": "curve_calibrated", "side": side, "punch": kind,
                                  "angle_min": profile.angle_min, "angle_max": profile.angle_max,
                                  "travel": profile.travel, "drop": profile.drop}), flush=True)
        if calibration.message != previous_message:
            print(json.dumps({"control": "curve_capture_status", "message": calibration.message},
                             ensure_ascii=False), flush=True)
        return calibration.status(captured)

    def run(self):
        camera = None
        started = time.perf_counter()
        try:
            if self.stop_event.is_set():
                return
            with base.create_landmarker(self.pose_content) as pose_model, create_gesture_recognizer(self.hand_content) as hand_model:
                if self.stop_event.is_set():
                    return
                camera, pending = base.open_camera(self.args.camera, self.args.backend)
                self.backend = camera.getBackendName()
                times = deque(maxlen=30)
                overlay_history = OverlayHistory()
                previous_ms, failures, last_diagnostic = -1, 0, started
                while not self.stop_event.is_set():
                    if pending is not None:
                        frame, pending, ok = pending, None, True
                    else:
                        ok, frame = camera.read()
                    if not ok or frame is None or not frame.size:
                        failures += 1
                        if failures >= 30:
                            raise RuntimeError("카메라 영상 수신이 끊겼습니다.")
                        self.stop_event.wait(0.03)
                        continue
                    failures = 0
                    captured = time.perf_counter()
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    timestamp_ms = max(previous_ms + 1, int(captured * 1000))
                    previous_ms = timestamp_ms
                    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                    inference_start = time.perf_counter()
                    pose_result = pose_model.detect_for_video(image, timestamp_ms)
                    gesture_result = hand_model.recognize_for_video(image, timestamp_ms)
                    inference_end = time.perf_counter()
                    if self.reset_event.is_set():
                        self.detector = BilateralPunchDetector(self.config)
                        self.apply_profiles()
                        if self.curve_calibration:
                            self.curve_calibration = CurveCalibration()
                            while not self.curve_requests.empty():
                                self.curve_requests.get_nowait()
                        self.dodge_detector = DodgeDetector()
                        overlay_history = OverlayHistory()
                        self.reset_event.clear()
                        if self.publish_events:
                            self.event_queue.put(("reset", None))
                        print(json.dumps({"control": "reset_calibration"}), flush=True)
                    if self.dodge_reset_event.is_set():
                        self.dodge_detector = DodgeDetector()
                        self.dodge_reset_event.clear()
                        if self.publish_events:
                            self.event_queue.put(("dodge_reset", None))
                    while True:
                        try:
                            side, requested_at = self.reference_requests.get_nowait()
                        except queue.Empty:
                            break
                        accepted = self.detector.arms[side].prepare_extension_reference(requested_at)
                        print(json.dumps({"control": "prepare_extension", "side": side, "accepted": accepted,
                                          "delay": self.config.reference_delay_seconds}), flush=True)
                    height, width = rgb.shape[:2]
                    observations, hands, pose = extract_observations(pose_result, gesture_result, width, height)
                    calibration_message = self.update_curve_calibration(captured, observations)
                    held_overlay = overlay_history.update(captured, pose, hands)
                    guard = guard_status(captured, pose, hands, observations, width, height)
                    self.guard_metrics["tracked_frames"] += int(guard.tracked)
                    self.guard_metrics["left_frames"] += int(guard.left)
                    self.guard_metrics["right_frames"] += int(guard.right)
                    self.guard_metrics["guard_frames"] += int(guard.active)
                    dodge_events = self.dodge_detector.update(captured, head_observation(pose, width, height),
                                                              guarding=guard.active)
                    dodge = self.dodge_detector.snapshot()
                    events = self.detector.update(captured, observations, suppress_attack=dodge.attack_blocked)
                    sample = defense_sample(guard, dodge)
                    if self.publish_events:
                        for dodge_event in dodge_events:
                            self.event_queue.put(("dodge", dodge_event))
                        # 게임이 큐를 중간에 읽어도 펀치보다 먼저 같은 프레임의 방어를 확인한다.
                        self.event_queue.put(("defense", sample))
                    arms = self.detector.snapshot()
                    for side, observation in observations.items():
                        if observation is not None and observation.valid():
                            metric = self.metrics[side]
                            metric["valid_frames"] += 1
                            metric["fist_frames"] += observation.fist_score >= self.config.fist_threshold
                            metric["open_frames"] += observation.open_hand
                            metric["max_fist_score"] = max(metric["max_fist_score"], observation.fist_score)
                            for name in ("angle", "reach"):
                                metric[name + "_min"] = min(metric[name + "_min"], getattr(observation, name))
                                metric[name + "_max"] = max(metric[name + "_max"], getattr(observation, name))
                    for event in events:
                        if self.publish_events:
                            self.event_queue.put(("punch", PunchDelivery(event, time.perf_counter())))
                        print(json.dumps({"event": event.phase, "side": event.side, "cycle": event.cycle,
                                          "punch": punch_name(event.side, event.kind),
                                          "elapsed": round(event.timestamp - started, 3)}), flush=True)
                    if self.args.diagnostics and captured - last_diagnostic >= 1:
                        last_diagnostic = captured
                        print(json.dumps({"diagnostic": {side: {
                            "state": view.state, "score": round(view.progress, 3),
                            "kind": view.kind,
                            "motion_tracking": bool(view.observation and view.observation.has_motion),
                            "motion": dict(self.detector.arms[side].motion.metrics),
                            "angle": round(view.observation.angle, 1) if view.observation else None,
                            "reach": round(view.observation.reach, 3) if view.observation else None,
                            "fist": round(view.observation.fist_score, 3) if view.observation else None,
                            "open": view.observation.open_hand if view.observation else None,
                            "reference": view.reference_ready,
                            "mode": view.reference_mode,
                            "arm_tracked": view.observation.arm_tracked if view.observation else False,
                            "hand_extent": round(view.observation.hand_extent, 3) if view.observation else None,
                            "hand_scale": round(view.observation.hand_scale, 3) if view.observation else None,
                            "reason": view.last_event,
                        } for side, view in arms.items()}}), flush=True)
                    times.append(inference_end)
                    fps = (len(times) - 1) / (times[-1] - times[0]) if len(times) > 1 else 0.0
                    self.frames += 1
                    with self.lock:
                        self.latest = ExperimentFrame(rgb, pose, hands, arms, captured,
                                                      (inference_end - inference_start) * 1000, fps, self.frames,
                                                      dodge, guard, sample,
                                                      held_overlay, calibration_message,
                                                      bool(self.curve_calibration and self.curve_calibration.active))
        except Exception as error:
            with self.lock:
                self.error = str(error)
            print(f"PUNCH_CHECK_ERROR: {error}", file=sys.stderr, flush=True)
        finally:
            if camera is not None:
                camera.release()

    def summary(self):
        return {"processed_frames": self.frames, "backend": self.backend, "error": self.error,
                "guard_metrics": dict(self.guard_metrics),
                "dodges": self.dodge_detector.snapshot().counts,
                "dodge_motions": self.dodge_detector.snapshot().motions,
                "stance": "southpaw", "extension_threshold": self.config.extension_threshold,
                "arms": {side: {"calibrated": detector.baseline is not None,
                                 "punch": PUNCH_TYPES[side],
                                 "extended": detector.extended, "completed": detector.completed,
                                 "interrupted": detector.interrupted,
                                 "techniques": dict(detector.techniques),
                                 "extension_reference": detector.extension_reference is not None,
                                 "reference_mode": detector.reference_mode,
                                 "guard_angle": round(detector.baseline.angle, 1) if detector.baseline else None,
                                 "extended_angle": round(detector.extension_reference.angle, 1) if detector.extension_reference else None}
                         for side, detector in self.detector.arms.items()},
                "metrics": self.metrics, "camera_closed": not self.is_alive()}


def draw_hand(screen, landmarks, rect, mirror, color):
    points = {}
    for index, (x, y) in enumerate(landmarks):
        if 0 <= x <= 1 and 0 <= y <= 1:
            x = 1 - x if mirror else x
            points[index] = (rect.x + int(x * (rect.width - 1)), rect.y + int(y * (rect.height - 1)))
    for a, b in HAND_CONNECTIONS:
        if a in points and b in points:
            pygame.draw.line(screen, color, points[a], points[b], 2)
    for point in points.values():
        pygame.draw.circle(screen, color, point, 3)


def draw_tracking_overlay(screen, frame, rect, mirror):
    now = time.perf_counter()
    held = getattr(frame, "held_overlay", None)
    joints = {i: point for i, (seen_at, point) in held.joints.items()
              if now - seen_at <= OVERLAY_HOLD_SECONDS} if held else {}
    base.draw_skeleton(screen, frame.pose, rect, mirror, held=joints)
    for side, hand in frame.hands.items():
        color = base.CYAN if side == "left" else base.PINK
        draw_hand(screen, ((p.x, p.y) for p in hand.landmarks), rect, mirror, color)
    if held:
        for seen_at, points in held.hands.values():
            if now - seen_at <= OVERLAY_HOLD_SECONDS:
                draw_hand(screen, points, rect, mirror, base.MUTED)


def draw_arm_panel(screen, side, view, y, fonts):
    _, body, small = fonts
    x, width = 740, 344
    color = base.CYAN if side == "left" else base.PINK
    pygame.draw.rect(screen, base.PANEL, (x, y, width, 240), border_radius=12)
    base.text(screen, body, f"{'왼손' if side == 'left' else '오른손'} · {punch_label(side, view.kind)}", (x + 14, y + 12), color)
    base.text(screen, body, STATE_TEXT[view.state], (x + 170, y + 12), base.GREEN if view.state == "READY" else base.TEXT)
    observation = view.observation
    fist = observation.fist_score if observation else 0
    reference_label = ("정면 주먹 기준" if view.reference_mode == "HAND_APPROACH" else
                       "팔 기준" if view.reference_ready else "끝 자세 보정 대기")
    base.text(screen, small, f"주먹 {fist:.2f}  |  {reference_label}", (x + 14, y + 49), color)
    detail = "손·팔 추적 대기"
    if observation:
        source = (f"각도 {observation.angle:.0f}° / 팔 {observation.reach:.2f}" if observation.arm_tracked
                  else "팔 가림 / 손 추적 중")
        detail = f"{source} / 진행 {min(100, view.progress * 100):.0f}%"
    base.text(screen, small, detail, (x + 14, y + 77), base.MUTED)
    progress = (view.calibration if view.state == "CALIBRATING" else
                1 - view.prepare_remaining if view.state == "PREPARING_EXTENSION" else
                view.capture_progress if view.state == "CAPTURING_EXTENSION" else min(1, view.progress))
    pygame.draw.rect(screen, base.BG, (x + 14, y + 112, width - 28, 12), border_radius=4)
    pygame.draw.rect(screen, color, (x + 14, y + 112, int((width - 28) * progress), 12), border_radius=4)
    base.text(screen, body, f"뻗기 {view.extended}    회수 완료 {view.completed}", (x + 14, y + 139))
    if view.state == "CALIBRATING":
        message = "팔을 접고 주먹 가드를 1초간 유지"
    elif view.state == "NEEDS_EXTENSION":
        message = f"[{1 if side == 'left' else 2}]키를 누르면 1초 뒤 끝 자세 보정"
    elif view.state == "PREPARING_EXTENSION":
        message = f"{view.prepare_remaining:.1f}초 뒤 시작 · 이 팔을 뻗으세요"
    elif view.state == "CAPTURING_EXTENSION":
        message = "뻗은 자세 유지 중… 보정 후 가드로 회수"
    elif view.state == "EXTENDED":
        message = "뻗기 인정. 처음 보정한 가드로 회수하세요"
    elif view.state == "RETURNING":
        message = "회수 중. 처음 가드 위치로 돌아오세요"
    else:
        message = "최근: " + view.last_event if view.last_event else "가드에서 한 손씩 뻗었다 회수하세요"
    base.wrapped_text(screen, small, message, x + 14, y + 181, width - 28, base.MUTED)


def draw_measurement(screen, fonts, now, measurement, ready, results, interrupted):
    pygame.draw.rect(screen, base.PANEL, (16, 491, 704, 135), border_radius=12)
    title, detail, color = "펀치 인식률 측정", "양손 보정 후 가드 자세에서 SPACE를 누르세요.", base.CYAN
    if results is not None:
        title, color = "측정 완료", base.GREEN
        for index, (kind, label) in enumerate((("jab", "오른손 잽"), ("cross", "왼손 크로스"))):
            count = results["punches"][kind]
            rate = count["correct"] / count["attempts"]
            wrong = sum(count["wrong"].values())
            line = f"{label} {rate:.0%}   정확 {count['correct']}/{count['attempts']}   오분류 {wrong}   누락 {count['missed']}"
            base.text(screen, fonts[1], line, (32, 529 + index * 25))
        detail = (f"가드·회피 {results['no_punch_seconds']}초 오검출 {results['no_punch_detections']}회"
                  f"   ·   안내 밖 또는 중복 인식 {results['extra']}회")
    elif interrupted:
        title, detail, color = "측정 중단", "카메라 입력이 끊겼어요. 영상이 돌아오면 R을 눌러 다시 준비하세요.", base.RED
    elif measurement is not None:
        trial = measurement.trial_at(now)
        if trial is not None:
            label = PUNCH_LABELS[trial.side]
            if now < trial.cue_at:
                title, detail = f"{label}  {trial.number}/{REPETITIONS}", "가드에서 기다리세요. ‘지금!’이 뜨면 한 번 치세요."
            elif now < trial.cue_at + PUNCH_SECONDS:
                title, detail, color = f"지금!  {label}  {trial.number}/{REPETITIONS}", "한 번 치고 바로 가드로 돌아오세요.", base.GREEN
            else:
                title, detail = f"{label}  {trial.number}/{REPETITIONS}", "가드로 돌아오세요."
        elif now < measurement.ends_at:
            title, detail = f"가드·회피만  {math.ceil(measurement.ends_at - now)}초", "펀치 없이 가드와 회피를 해보세요."
        else:
            title, detail = "집계 중", "마지막 카메라 프레임을 처리하고 있어요."
    elif ready:
        detail = "SPACE 시작  ·  ‘지금!’이 뜰 때마다 평소 속도로 한 번씩 치세요."
    base.text(screen, fonts[0] if results is None else fonts[1], title, (32, 501), color)
    base.text(screen, fonts[2], detail, (32, 591), base.MUTED)


def run_preview(args, pose_content, hand_content):
    pygame.display.init()
    pygame.font.init()
    worker = PunchWorker(pose_content, hand_content, args, publish_events=args.measure, profile_path=PROFILE_PATH)
    try:
        screen = pygame.display.set_mode((1100, 700))
        pygame.display.set_caption("Shadow Fighter | Left Right Punch Test")
        fonts = base.fonts()
        clock = pygame.time.Clock()
        video_area = pygame.Rect(16, 98, 704, 384 if args.measure else 528)
        empty = BilateralPunchDetector(worker.config).snapshot()
        mirror, running, sequence, image_mirror = not args.no_mirror, True, -1, None
        image_surface, image_rect = None, video_area
        worker.start()
        started = time.perf_counter()
        measurement = results = None
        interrupted = False
        calibration_requested_at = started
        while running:
            start_requested = False
            measuring = measurement is not None and results is None and not interrupted
            for event in pygame.event.get():
                if event.type == pygame.QUIT or event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                    running = False
                elif event.type == pygame.KEYDOWN and event.key == pygame.K_m:
                    mirror = not mirror
                elif args.measure and event.type == pygame.KEYDOWN and event.key == pygame.K_SPACE:
                    start_requested = True
                elif args.measure and event.type == pygame.KEYDOWN and event.key == pygame.K_r:
                    measurement = results = None
                    interrupted = measuring = False
                elif not measuring and event.type == pygame.KEYDOWN and event.key == pygame.K_c:
                    calibration_requested_at = time.perf_counter()
                    worker.reset_event.set()
                elif not measuring and event.type == pygame.KEYDOWN and event.key in (pygame.K_1, pygame.K_KP1, pygame.K_2, pygame.K_KP2):
                    side = "left" if event.key in (pygame.K_1, pygame.K_KP1) else "right"
                    calibration_requested_at = time.perf_counter()
                    worker.reference_requests.put((side, calibration_requested_at))
                elif args.calibrate_punches and event.type == pygame.KEYDOWN and event.key in CURVE_KEY_BINDINGS:
                    worker.curve_requests.put((*CURVE_KEY_BINDINGS[event.key], time.perf_counter()))
            now = time.perf_counter()
            if args.duration is not None and now - started >= args.duration:
                running = False
            # 이 스냅샷까지의 이벤트는 아래에서 큐를 읽을 때 이미 발표되어 있다.
            frame, error = worker.snapshot()
            age_ms = (now - frame.captured_at) * 1000 if frame else 0
            arms = frame.arms if frame else empty
            if args.measure:
                fresh = frame is not None and not error and age_ms <= 500
                ready = (fresh and frame.captured_at >= calibration_requested_at
                         and frame.dodge.calibration >= 1 and frame.dodge.tracked
                         and all(arm.state == "READY" and arm.reference_ready for arm in arms.values()))
                if start_requested and measurement is None and ready:
                    measurement = PunchMeasurement(now)
                    measuring = True
                while True:
                    try:
                        kind, payload = worker.event_queue.get_nowait()
                    except queue.Empty:
                        break
                    if measuring and kind == "punch":
                        measurement.observe(payload.event)
                if measuring:
                    if fresh and frame.captured_at >= measurement.ends_at:
                        results = measurement.summary()
                        print(json.dumps({"punch_measurement": results}), flush=True)
                    elif not fresh:
                        interrupted = True
            screen.fill(base.BG)
            base.text(screen, fonts[0], "양손 주먹 · 뻗기와 회수 실험", (16, 14))
            base.text(screen, fonts[2], "사우스포: 오른손 잽 · 왼손 크로스  |  가드 → 1·2키 보정 → 시험", (18, 57), base.MUTED)
            pygame.draw.rect(screen, base.PANEL, video_area)
            if frame:
                if frame.sequence != sequence or mirror != image_mirror:
                    height, width = frame.rgb.shape[:2]
                    raw = pygame.image.frombuffer(frame.rgb.tobytes(), (width, height), "RGB").convert()
                    if mirror:
                        raw = pygame.transform.flip(raw, True, False)
                    scale = min(video_area.width / width, video_area.height / height)
                    size = (int(width * scale), int(height * scale))
                    image_surface = pygame.transform.smoothscale(raw, size)
                    image_rect = image_surface.get_rect(center=video_area.center)
                    sequence, image_mirror = frame.sequence, mirror
                screen.blit(image_surface, image_rect)
                if age_ms <= 500 and not error:
                    draw_tracking_overlay(screen, frame, image_rect, mirror)
            else:
                base.text(screen, fonts[1], "카메라와 두 모델을 준비하고 있습니다…", (95, 330), base.MUTED)
            if error or age_ms > 500:
                base.wrapped_text(screen, fonts[1], error or "영상 지연: 현재 결과를 판정에 사용하지 않습니다.", 32, 112, 670, base.RED)
            draw_arm_panel(screen, "left", arms["left"], 98, fonts)
            draw_arm_panel(screen, "right", arms["right"], 354, fonts)
            stats = f"화면 {clock.get_fps():.0f} FPS"
            if frame:
                stats += f"  |  영상 {frame.fps:.1f} FPS  |  두 모델 {frame.inference_ms:.0f} ms  |  결과 경과 {age_ms:.0f} ms"
            if args.measure:
                draw_measurement(screen, fonts, now, measurement, ready, results, interrupted)
                base.text(screen, fonts[2], stats, (18, 636), base.MUTED)
                base.text(screen, fonts[2], "1·2 양손 보정   SPACE 시작   R 재측정   ESC 종료", (18, 671), base.MUTED)
            elif args.calibrate_punches:
                if frame and frame.calibration_message:
                    base.text(screen, fonts[1], frame.calibration_message, (18, 664), base.CYAN)
                base.text(screen, fonts[2], "3/4 왼손/오른손 훅  ·  5/6 왼손/오른손 어퍼  ·  ESC 종료", (18, 636), base.MUTED)
            else:
                base.text(screen, fonts[2], stats, (18, 636), base.MUTED)
                base.text(screen, fonts[2], "1: 왼팔 뻗기 보정  2: 오른팔 뻗기 보정  C: 전체 초기화  M: 거울 보기  ESC: 종료", (18, 671), base.MUTED)
            pygame.display.flip()
            clock.tick(60)
    finally:
        worker.stop_event.set()
        if worker.ident is not None:
            worker.join(timeout=3)
        pygame.quit()
    print(json.dumps(worker.summary()), flush=True)
    return 1 if worker.error or worker.is_alive() else 0


def self_test(pose_content, hand_content):
    os.environ["SDL_VIDEODRIVER"] = "dummy"
    try:
        pygame.display.init()
        pygame.font.init()
        screen = pygame.display.set_mode((1100, 700))
        fonts = base.fonts()
        with base.create_landmarker(pose_content) as pose_model, create_gesture_recognizer(hand_content) as hand_model:
            blank = np.zeros((480, 640, 3), dtype=np.uint8)
            for timestamp in (0, 33, 66):
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=blank)
                pose_result = pose_model.detect_for_video(image, timestamp)
                gesture_result = hand_model.recognize_for_video(image, timestamp)
                if pose_result.pose_landmarks or gesture_result.hand_landmarks:
                    raise RuntimeError("빈 영상에서 예상하지 못한 몸 또는 손 검출")
                observations, hands, pose = extract_observations(pose_result, gesture_result, 640, 480)
                if any(value is not None for value in observations.values()) or hands or pose:
                    raise RuntimeError("빈 영상 처리 오류")
        for side, view in BilateralPunchDetector().snapshot().items():
            draw_arm_panel(screen, side, view, 98 if side == "left" else 354, fonts)
        pygame.display.flip()
        print("PUNCH_SELF_TEST_OK: both models, empty detections, panel rendering (dummy driver).")
        return 0
    finally:
        pygame.quit()


def main():
    parser = argparse.ArgumentParser(description="Experimental left/right fist extension and return")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--backend", choices=("auto", "dshow", "msmf"), default="auto")
    parser.add_argument("--duration", type=float)
    parser.add_argument("--fist-threshold", type=float, default=0.5)
    parser.add_argument("--no-mirror", action="store_true")
    parser.add_argument("--diagnostics", action="store_true", help="Print aggregate features once per second; no file recording")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--calibrate-punches", action="store_true", help="Teach hooks and uppercuts with labeled repetitions")
    modes.add_argument("--measure", action="store_true", help="Measure jab and cross recognition with timed prompts")
    parser.add_argument("--download-model", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if (args.camera < 0 or not 0 < args.fist_threshold <= 1
            or args.duration is not None and (not math.isfinite(args.duration) or args.duration <= 0)):
        parser.error("invalid camera, duration, or fist threshold")
    if sys.version_info[:2] != (3, 12):
        print("프로젝트의 .venv Python 3.12로 실행하세요.", file=sys.stderr)
        return 1
    try:
        pose_content = base.model_bytes(args.download_model)
        hand_content = gesture_model_bytes(args.download_model)
        if args.download_model:
            print("MODELS_READY: pose and gesture model hashes verified.")
            return 0
        return self_test(pose_content, hand_content) if args.self_test else run_preview(args, pose_content, hand_content)
    except KeyboardInterrupt:
        return 130
    except Exception as error:
        print(f"PUNCH_CHECK_ERROR: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
