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
from punch_detector import BilateralPunchDetector, PunchConfig, punch_name
from punch_features import extract_observations
from dodge_detector import DodgeDetector, head_observation
from guard_detector import GuardStatus, guard_status
from defense_practice import DefenseSample, defense_sample
from punch_delivery import PunchDelivery

cv2, mp, np, pygame = base.cv2, base.mp, base.np, base.pygame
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


class PunchWorker(threading.Thread):
    """두 모델과 상태 머신은 같은 프레임을 순서대로 처리한다."""

    def __init__(self, pose_content, hand_content, args, publish_events=False):
        super().__init__(name="punch-camera", daemon=True)
        self.pose_content, self.hand_content, self.args = pose_content, hand_content, args
        self.config = PunchConfig(fist_threshold=args.fist_threshold)
        self.detector = BilateralPunchDetector(self.config)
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
                        self.dodge_detector = DodgeDetector()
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
                    guard = guard_status(captured, pose, hands, observations, width, height)
                    self.guard_metrics["tracked_frames"] += int(guard.tracked)
                    self.guard_metrics["left_frames"] += int(guard.left)
                    self.guard_metrics["right_frames"] += int(guard.right)
                    self.guard_metrics["guard_frames"] += int(guard.active)
                    events = self.detector.update(captured, observations)
                    if self.publish_events:
                        for dodge_event in self.dodge_detector.update(captured, head_observation(pose, width, height)):
                            self.event_queue.put(("dodge", dodge_event))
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
                    if self.publish_events:
                        self.event_queue.put(("defense", defense_sample(guard, self.dodge_detector.snapshot())))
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
                                                      self.dodge_detector.snapshot(), guard,
                                                      defense_sample(guard, self.dodge_detector.snapshot()))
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


def draw_hands(screen, hands, rect, mirror):
    for side, hand in hands.items():
        color = base.CYAN if side == "left" else base.PINK
        points = {}
        for index, point in enumerate(hand.landmarks):
            if 0 <= point.x <= 1 and 0 <= point.y <= 1:
                x = 1 - point.x if mirror else point.x
                points[index] = (rect.x + int(x * (rect.width - 1)), rect.y + int(point.y * (rect.height - 1)))
        for a, b in HAND_CONNECTIONS:
            if a in points and b in points:
                pygame.draw.line(screen, color, points[a], points[b], 2)
        for point in points.values():
            pygame.draw.circle(screen, color, point, 3)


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


def run_preview(args, pose_content, hand_content):
    pygame.display.init()
    pygame.font.init()
    worker = PunchWorker(pose_content, hand_content, args)
    try:
        screen = pygame.display.set_mode((1100, 700))
        pygame.display.set_caption("Shadow Fighter | Left Right Punch Test")
        fonts = base.fonts()
        clock = pygame.time.Clock()
        video_area = pygame.Rect(16, 98, 704, 528)
        empty = BilateralPunchDetector(worker.config).snapshot()
        mirror, running, sequence, image_mirror = not args.no_mirror, True, -1, None
        image_surface, image_rect = None, video_area
        worker.start()
        started = time.perf_counter()
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT or event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                    running = False
                elif event.type == pygame.KEYDOWN and event.key == pygame.K_m:
                    mirror = not mirror
                elif event.type == pygame.KEYDOWN and event.key == pygame.K_c:
                    worker.reset_event.set()
                elif event.type == pygame.KEYDOWN and event.key in (pygame.K_1, pygame.K_KP1):
                    worker.reference_requests.put(("left", time.perf_counter()))
                elif event.type == pygame.KEYDOWN and event.key in (pygame.K_2, pygame.K_KP2):
                    worker.reference_requests.put(("right", time.perf_counter()))
            if args.duration is not None and time.perf_counter() - started >= args.duration:
                running = False
            frame, error = worker.snapshot()
            age_ms = (time.perf_counter() - frame.captured_at) * 1000 if frame else 0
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
                    if frame.pose:
                        base.draw_skeleton(screen, frame.pose, image_rect, mirror)
                    draw_hands(screen, frame.hands, image_rect, mirror)
            else:
                base.text(screen, fonts[1], "카메라와 두 모델을 준비하고 있습니다…", (95, 330), base.MUTED)
            if error or age_ms > 500:
                base.wrapped_text(screen, fonts[1], error or "영상 지연: 현재 결과를 판정에 사용하지 않습니다.", 32, 112, 670, base.RED)
            arms = frame.arms if frame else empty
            draw_arm_panel(screen, "left", arms["left"], 98, fonts)
            draw_arm_panel(screen, "right", arms["right"], 354, fonts)
            stats = f"화면 {clock.get_fps():.0f} FPS"
            if frame:
                stats += f"  |  영상 {frame.fps:.1f} FPS  |  두 모델 {frame.inference_ms:.0f} ms  |  결과 경과 {age_ms:.0f} ms"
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
