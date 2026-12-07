r"""웹캠, MediaPipe Pose Landmarker, Pygame을 함께 점검하는 실행 파일.

실행: .\.venv\Scripts\python.exe .\check_setup.py
영상과 관절 좌표는 메모리에서만 처리하며 파일로 저장하지 않습니다.
"""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import ssl
import sys
import tempfile
import threading
import time
import urllib.request

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import certifi
import cv2
import mediapipe as mp
from mediapipe.tasks.python import vision
import numpy as np
import pygame


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "assets" / "models" / "pose_landmarker_lite.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
)
MODEL_SHA256 = "59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a"
JOINTS = (0, 11, 12, 13, 14, 15, 16, 23, 24)
CONNECTIONS = ((11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
               (11, 23), (12, 24), (23, 24))
BG, PANEL, TEXT, MUTED = (14, 20, 32), (24, 34, 49), (234, 241, 250), (152, 170, 191)
GREEN, CYAN, PINK, RED = (91, 224, 165), (78, 204, 255), (255, 126, 180), (255, 133, 120)


def model_bytes(download: bool = False) -> bytes:
    """버전과 SHA-256을 고정하고, 다운로드가 끝난 파일만 채택한다."""
    if not MODEL_PATH.exists():
        if not download:
            raise RuntimeError("모델 파일이 없습니다. 먼저 check_setup.py --download-model을 실행하세요.")
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            context = ssl.create_default_context(cafile=certifi.where())
            with urllib.request.urlopen(MODEL_URL, timeout=45, context=context) as response:
                content = response.read(16 * 1024 * 1024)
            if hashlib.sha256(content).hexdigest() != MODEL_SHA256:
                raise RuntimeError("다운로드한 모델의 SHA-256이 일치하지 않습니다.")
            with tempfile.NamedTemporaryFile(dir=MODEL_PATH.parent, suffix=".part", delete=False) as stream:
                temporary = Path(stream.name)
                stream.write(content)
            temporary.replace(MODEL_PATH)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    content = MODEL_PATH.read_bytes()
    if hashlib.sha256(content).hexdigest() != MODEL_SHA256:
        raise RuntimeError("모델 파일이 손상되었거나 지정한 버전과 다릅니다.")
    return content


def create_landmarker(content: bytes):
    # bytes로 전달하면 Windows의 한글 폴더 경로를 네이티브 모델 로더에 넘기지 않아도 된다.
    options = vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_buffer=content, delegate=mp.tasks.BaseOptions.Delegate.CPU
        ),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
        output_segmentation_masks=False,
    )
    return vision.PoseLandmarker.create_from_options(options)


def joint_visible(joint) -> bool:
    return (
        0 <= joint.x <= 1 and 0 <= joint.y <= 1
        and (joint.visibility is None or joint.visibility >= 0.5)
        and (joint.presence is None or joint.presence >= 0.5)
    )


def open_camera(index: int, backend: str):
    choices = {
        "auto": (cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY) if os.name == "nt" else (cv2.CAP_ANY,),
        "dshow": (cv2.CAP_DSHOW,),
        "msmf": (cv2.CAP_MSMF,),
    }
    for api in choices[backend]:
        camera, accepted = None, False
        try:
            camera = cv2.VideoCapture(index, api)
            if camera.isOpened():
                camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                camera.set(cv2.CAP_PROP_FPS, 30)
                for _ in range(5):
                    ok, first = camera.read()
                    if ok and first is not None and first.size:
                        accepted = True
                        return camera, first
        except cv2.error:
            # 실패한 드라이버를 정리한 뒤 다음 백엔드를 시험한다.
            pass
        finally:
            if camera is not None and not accepted:
                camera.release()
    raise RuntimeError(
        f"카메라 {index}에서 영상을 받지 못했습니다. 다른 카메라 앱을 닫고 다시 실행하세요. "
        "외장 웹캠은 --camera 1을 시험하세요."
    )


@dataclass(frozen=True)
class PoseFrame:
    rgb: np.ndarray
    landmarks: tuple
    captured_at: float
    inference_ms: float
    tracking_fps: float
    sequence: int
    visible_count: int


class CameraWorker(threading.Thread):
    """작업 스레드는 촬영·추론만 하고, 가장 최근 결과 한 개를 공유한다."""

    def __init__(self, content: bytes, camera_index: int, backend: str):
        super().__init__(name="pose-camera", daemon=True)
        self.content, self.camera_index, self.backend = content, camera_index, backend
        self.stop_event = threading.Event()
        self.lock = threading.Lock()
        self.latest = None
        self.error = ""
        self.backend_name = "준비 중"
        self.processed = self.pose_frames = self.max_visible = 0

    def snapshot(self):
        with self.lock:
            return self.latest, self.error, self.backend_name

    def run(self):
        camera = None
        try:
            if self.stop_event.is_set():
                return
            with create_landmarker(self.content) as landmarker:
                if self.stop_event.is_set():
                    return
                camera, pending = open_camera(self.camera_index, self.backend)
                with self.lock:
                    self.backend_name = camera.getBackendName()
                times = deque(maxlen=30)
                failures, previous_ms = 0, -1
                while not self.stop_event.is_set():
                    if pending is not None:
                        frame, pending = pending, None
                        ok = True
                    else:
                        ok, frame = camera.read()
                    if not ok or frame is None or not frame.size:
                        failures += 1
                        if failures >= 30:
                            raise RuntimeError("카메라 영상 수신이 끊겼습니다. 연결 상태를 확인하세요.")
                        self.stop_event.wait(0.03)
                        continue
                    failures = 0
                    captured = time.perf_counter()
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    # 실제 경과 시간을 쓰되 같은 밀리초가 반복되지 않게 한다.
                    timestamp_ms = max(previous_ms + 1, int(captured * 1000))
                    previous_ms = timestamp_ms
                    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                    started = time.perf_counter()
                    result = landmarker.detect_for_video(image, timestamp_ms)
                    finished = time.perf_counter()
                    landmarks = tuple(result.pose_landmarks[0]) if result.pose_landmarks else ()
                    visible = sum(joint_visible(landmarks[i]) for i in JOINTS) if landmarks else 0
                    times.append(finished)
                    fps = (len(times) - 1) / (times[-1] - times[0]) if len(times) > 1 else 0.0
                    with self.lock:
                        self.processed += 1
                        self.pose_frames += bool(landmarks)
                        self.max_visible = max(self.max_visible, visible)
                        self.latest = PoseFrame(
                            rgb, landmarks, captured, (finished - started) * 1000,
                            fps, self.processed, visible,
                        )
        except Exception as error:
            with self.lock:
                self.error = str(error)
            print(f"CAMERA_ERROR: {error}", file=sys.stderr, flush=True)
        finally:
            if camera is not None:
                camera.release()


def fonts():
    font_path = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / "malgun.ttf"
    name = str(font_path) if font_path.exists() else pygame.font.match_font("dejavusans")
    return [pygame.font.Font(name, size) for size in (28, 19, 16)]


def text(screen, font, message, position, color=TEXT):
    screen.blit(font.render(message, True, color), position)


def wrapped_text(screen, font, message, x, y, width, color=TEXT):
    line = ""
    for character in message:
        if font.size(line + character)[0] > width:
            text(screen, font, line, (x, y), color)
            y += font.get_linesize()
            line = ""
        line += character
    text(screen, font, line, (x, y), color)
    return y + font.get_linesize()


def draw_skeleton(screen, landmarks, rect, mirror, *, held=None):
    held = held or {}
    points = {}
    for index in JOINTS:
        if index < len(landmarks) and joint_visible(landmarks[index]):
            x, y = landmarks[index].x, landmarks[index].y
        elif index in held:
            x, y = held[index]
        else:
            continue
        x = 1 - x if mirror else x
        points[index] = (rect.x + int(x * (rect.width - 1)), rect.y + int(y * (rect.height - 1)))
    for start, end in CONNECTIONS:
        if start in points and end in points:
            color = MUTED if start in held or end in held else GREEN
            pygame.draw.line(screen, color, points[start], points[end], 3)
    for index, point in points.items():
        color = CYAN if index == 15 else PINK if index == 16 else GREEN
        pygame.draw.circle(screen, BG, point, 8)
        pygame.draw.circle(screen, MUTED if index in held else color, point, 5)


def run_preview(args, content: bytes) -> int:
    pygame.display.init()
    pygame.font.init()
    worker = CameraWorker(content, args.camera, args.backend)
    try:
        screen = pygame.display.set_mode((1100, 700))
        pygame.display.set_caption("Shadow Fighter | Setup Check")
        title_font, body_font, small_font = fonts()
        clock = pygame.time.Clock()
        video_area = pygame.Rect(20, 90, 760, 570)
        worker.start()
        start = time.perf_counter()
        running, mirror = True, not args.no_mirror
        image_surface, sequence, image_mirror = None, -1, mirror
        image_rect = video_area
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT or event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                    running = False
                elif event.type == pygame.KEYDOWN and event.key == pygame.K_m:
                    mirror = not mirror
            if args.duration is not None and time.perf_counter() - start >= args.duration:
                running = False
            frame, error, backend_name = worker.snapshot()
            age_ms = (time.perf_counter() - frame.captured_at) * 1000 if frame else 0.0
            screen.fill(BG)
            text(screen, title_font, "Shadow Fighter · 환경 실행 점검", (20, 18))
            text(screen, small_font, "카메라 영상 → 관절 추정 → Pygame 화면", (22, 57), MUTED)
            pygame.draw.rect(screen, PANEL, video_area)
            if frame is not None:
                if frame.sequence != sequence or image_mirror != mirror:
                    height, width = frame.rgb.shape[:2]
                    raw = pygame.image.frombuffer(frame.rgb.tobytes(), (width, height), "RGB").convert()
                    if mirror:
                        raw = pygame.transform.flip(raw, True, False)
                    scale = min(video_area.width / width, video_area.height / height)
                    size = (max(1, int(width * scale)), max(1, int(height * scale)))
                    image_surface = pygame.transform.smoothscale(raw, size)
                    image_rect = image_surface.get_rect(center=video_area.center)
                    sequence, image_mirror = frame.sequence, mirror
                screen.blit(image_surface, image_rect)
                if frame.landmarks and age_ms <= 500 and not error:
                    draw_skeleton(screen, frame.landmarks, image_rect, mirror)
            else:
                text(screen, body_font, "모델과 카메라를 준비하고 있습니다…", (145, 350), MUTED)
            pygame.draw.rect(screen, (52, 70, 90), video_area, 1)

            x, y = 805, 100
            if error:
                status, color = "카메라 점검 필요", RED
            elif frame is None:
                status, color = "연결 중", MUTED
            elif age_ms > 500:
                status, color = "영상 지연", RED
            elif frame.visible_count >= 5:
                status, color = "상체 추적 중", GREEN
            else:
                status, color = "머리와 양팔을 보여주세요", MUTED
            text(screen, body_font, status, (x, y), color)
            for label, value in (
                ("화면 FPS", f"{clock.get_fps():.1f}"),
                ("영상 처리 FPS", f"{frame.tracking_fps:.1f}" if frame else "-"),
                ("추론 시간", f"{frame.inference_ms:.1f} ms" if frame else "-"),
                ("결과 경과 시간", f"{age_ms:.0f} ms" if frame else "-"),
                ("상체 관절", f"{frame.visible_count}/9" if frame else "0/9"),
                ("카메라", f"{args.camera} / {backend_name}"),
                ("거울 보기", "켜짐" if mirror else "꺼짐"),
            ):
                y += 49
                text(screen, small_font, label, (x, y), MUTED)
                text(screen, body_font, value, (x, y + 19))
            text(screen, small_font, "왼손목", (x, 510), CYAN)
            text(screen, small_font, "오른손목", (x + 105, 510), PINK)
            wrapped_text(screen, small_font, error or "머리, 어깨, 팔꿈치, 손목이 화면 안에 들어오도록 서세요.", x, 550, 270, RED if error else MUTED)
            text(screen, small_font, "ESC: 종료   |   M: 거울 보기 전환   |   영상 저장 없음", (22, 674), MUTED)
            pygame.display.flip()
            clock.tick(60)
    finally:
        worker.stop_event.set()
        if worker.ident is not None:
            worker.join(timeout=3)
        pygame.quit()
    if worker.is_alive():
        print("Camera shutdown timed out; camera driver may be busy.", file=sys.stderr)
        return 1
    print(json.dumps({
        "camera": args.camera, "backend": worker.backend_name,
        "processed_frames": worker.processed, "pose_frames": worker.pose_frames,
        "max_visible_joints": worker.max_visible, "error": worker.error,
        "camera_closed": True,
    }), flush=True)
    return 1 if worker.error else 0


def self_test(content: bytes) -> int:
    """카메라 없이 모델 추론·렌더링·검출 없음 처리를 확인한다."""
    os.environ["SDL_VIDEODRIVER"] = "dummy"
    try:
        pygame.display.init()
        pygame.font.init()
        screen = pygame.display.set_mode((640, 480))
        image = np.zeros((480, 640, 3), dtype=np.uint8)
        with create_landmarker(content) as landmarker:
            for timestamp in (0, 33, 66):
                result = landmarker.detect_for_video(
                    mp.Image(image_format=mp.ImageFormat.SRGB, data=image), timestamp
                )
                if result.pose_landmarks:
                    raise RuntimeError("빈 영상에서 예상하지 못한 자세가 검출되었습니다.")
        screen.blit(pygame.image.frombuffer(image.tobytes(), (640, 480), "RGB"), (0, 0))
        text(screen, fonts()[1], "환경 점검", (10, 10))
        pygame.display.flip()
        print("SELF_TEST_OK: model SHA-256, 3 inference frames, Pygame rendering (dummy driver).")
        return 0
    finally:
        pygame.quit()


def main() -> int:
    parser = argparse.ArgumentParser(description="Webcam + Pose Landmarker + Pygame setup check")
    parser.add_argument("--camera", type=int, default=0, help="Camera index (default: 0)")
    parser.add_argument("--backend", choices=("auto", "dshow", "msmf"), default="auto")
    parser.add_argument("--duration", type=float, help="Close automatically after N seconds")
    parser.add_argument("--no-mirror", action="store_true")
    parser.add_argument("--download-model", action="store_true", help="Download/verify model and exit")
    parser.add_argument("--self-test", action="store_true", help="Offline inference/rendering check")
    args = parser.parse_args()
    if args.camera < 0 or args.duration is not None and args.duration <= 0:
        parser.error("camera must be >= 0 and duration must be > 0")
    if sys.version_info[:2] != (3, 12):
        print("이 프로젝트의 .venv Python 3.12로 실행하세요.", file=sys.stderr)
        return 1
    try:
        content = model_bytes(download=args.download_model)
        if args.download_model:
            print(f"MODEL_READY: {MODEL_PATH.name} / SHA256={MODEL_SHA256}")
            return 0
        return self_test(content) if args.self_test else run_preview(args, content)
    except KeyboardInterrupt:
        return 130
    except Exception as error:
        print(f"SETUP_ERROR: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
