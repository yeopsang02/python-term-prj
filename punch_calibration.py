"""사용자가 지정한 훅·어퍼컷에서 게임 판정용 범위만 보정한다."""

from collections import defaultdict
from dataclasses import asdict
import json
import math
from pathlib import Path
from statistics import median
from tempfile import NamedTemporaryFile

from punch_motion import CurveProfile, PunchMotion


PROFILE_PATH = Path(__file__).resolve().parent / "assets" / "local" / "punch_profile.json"
CURVE_KEYS = (("left", "hook"), ("right", "hook"), ("left", "uppercut"), ("right", "uppercut"))
REPETITIONS = 3


def load_profiles(path):
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload["version"] != 1:
            return {}
        profiles = {}
        for side, kind in CURVE_KEYS:
            value = payload["curves"].get(f"{side}_{kind}")
            if isinstance(value, dict):
                profile = CurveProfile(**value)
                if (0 <= profile.angle_min < profile.angle_max <= 175
                        and .10 <= profile.travel <= .5 and 0 <= profile.drop <= .3):
                    profiles[side, kind] = profile
        return profiles
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return {}


def save_profiles(path, profiles):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"version": 1, "curves": {f"{side}_{kind}": asdict(profile)
                                      for (side, kind), profile in profiles.items()}}
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(payload, stream, indent=2, allow_nan=False)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


class CurveCapture:
    def __init__(self, side, kind, now, arm):
        self.side, self.kind = side, kind
        self.starts_at, self.ends_at = now + 1, now + 7
        self.reference = arm.baseline
        self.motion = PunchMotion(side, arm.config)
        self.last_fist = None
        self.last_angle = None
        self.guard = None
        self.best = None
        self.best_distance = 0.0
        self.finished = False

    def update(self, now, observation):
        if now < self.starts_at or now > self.ends_at or self.finished:
            return
        if observation is None or not observation.has_motion or not observation.valid(allow_preparation=True):
            return
        if observation.open_hand:
            self.motion.clear()
            self.last_fist = self.last_angle = self.guard = self.best = None
            return
        if observation.fist_score >= self.motion.config.fist_threshold:
            self.last_fist = now
        fist_recent = self.last_fist is not None and now - self.last_fist <= self.motion.config.motion_window + .10
        if self.guard is None:
            if not fist_recent or math.hypot(observation.wrist_x - self.reference.wrist_x,
                          observation.wrist_y - self.reference.wrist_y) > .30:
                return
            self.guard = observation
        distance = math.hypot(observation.wrist_x - self.guard.wrist_x,
                              observation.wrist_y - self.guard.wrist_y)
        if self.best:
            self.best_distance = max(self.best_distance, distance)
            if distance <= min(.30, self.best_distance - .08):
                self.finished = True
                return
        if not fist_recent:
            return
        self.motion.observe(now, observation)
        path = self.motion.path(observation, self.guard)
        if path is None:
            return
        if observation.arm_tracked and 20 <= observation.angle <= 170:
            self.last_angle = now, observation.angle
        if not self.last_angle or now - self.last_angle[0] > .12 or not observation.attack_band:
            return
        if self.kind == "hook":
            travel, drop = path.inward, 0.0
            shaped = self.motion.hook_path(path, observation, .20, .10)
        else:
            travel, drop = path.rise, path.drop
            shaped = self.motion.upper_path(path, observation, self.guard, .20, .10)
        if shaped and (self.best is None or travel > self.best[1]):
            self.best = (self.last_angle[1], travel, drop)
            self.best_distance = max(self.best_distance, distance)


class CurveCalibration:
    def __init__(self):
        self.active = None
        self.samples = defaultdict(list)
        self.message = "3/4 훅 · 5/6 어퍼 (왼손/오른손). 먼저 1/2 직선 보정."

    def start(self, now, side, kind, arm):
        if self.active is not None:
            return False
        if (arm.state not in ("READY", "WAIT_GUARD", "EXTENDING", "EXTENDED", "RETURNING")
                or not arm.baseline or not arm.baseline.has_motion):
            self.message = "해당 손의 1/2 직선 보정을 마치고 가드로 돌아와 주세요."
            return False
        self.active = CurveCapture(side, kind, now, arm)
        return True

    def status(self, now):
        capture = self.active
        if capture is None:
            return self.message
        hand = "왼손" if capture.side == "left" else "오른손"
        technique = "훅" if capture.kind == "hook" else "어퍼"
        step = "가드를 유지하세요" if now < capture.starts_at else "한 번 하고 가드로 돌아오세요"
        return f"{hand} {technique} {len(self.samples[capture.side, capture.kind]) + 1}/3 · {step}"

    def update(self, now, observations):
        capture = self.active
        if capture is None:
            return None
        capture.update(now, observations[capture.side])
        if not capture.finished:
            if now >= capture.ends_at:
                self.active = None
                if capture.guard is None:
                    self.message = "시작 가드를 못 찾았어요. 주먹을 가드에 두고 다시 눌러 주세요."
                elif capture.best is None:
                    self.message = "지정한 동작을 못 찾았어요. 팔이 화면에 보이게 다시 해 주세요."
                else:
                    self.message = "가드 복귀를 못 찾았어요. 동작 뒤 처음 위치로 돌아와 주세요."
            return None
        self.active = None
        key = capture.side, capture.kind
        samples = self.samples[key]
        samples.append(capture.best)
        if len(samples) < REPETITIONS:
            self.message = f"{len(samples)}/3회 확인. 같은 키를 눌러 한 번 더 해 주세요."
            return None
        angles, travels, drops = zip(*samples)
        samples.clear()
        center = median(angles)
        spread = max(23, max(abs(angle - center) for angle in angles) + 12)
        if spread > 42:
            self.message = "각도 차이가 커요. 같은 손과 동작으로 세 번 다시 해 주세요."
            return None
        if capture.kind == "hook":
            travel, drop = max(.14, min(.24, median(travels) * .70)), 0.0
        else:
            travel = max(.18, min(.30, median(travels) * .70))
            drop = max(.08, min(.14, median(drops) * .70))
        profile = CurveProfile(round(max(0, center - spread), 1), round(min(175, center + spread), 1),
                               round(travel, 3), round(drop, 3))
        return key, profile
