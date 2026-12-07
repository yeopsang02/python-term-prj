"""합장한 두 손의 상대 움직임으로 플레이어의 1회 부활을 판정한다."""

from collections import deque
from dataclasses import dataclass
import math

from punch_features import pose_point_valid


RUB_SECONDS = 5.
DOWN_COUNT_SECONDS = 10.
RUB_GRACE_SECONDS = .30
SAMPLE_MAX_GAP = .5


@dataclass(frozen=True)
class PrayerObservation:
    left: tuple
    right: tuple


def prayer_observation(pose, hands, width, height):
    if len(pose) < 21 or not all(pose_point_valid(pose[i]) for i in (11, 12)):
        return None
    pixel = lambda p: (p.x * width, p.y * height)
    shoulder = [pixel(pose[i]) for i in (11, 12)]
    scale = math.dist(*shoulder)
    if scale < 20:
        return None
    center = tuple((a + b) / 2 for a, b in zip(*shoulder))
    palms, wrists = {}, {}
    for side, wrist_id, finger_ids in (("left", 15, (17, 19)), ("right", 16, (18, 20))):
        hand = hands.get(side)
        pose_fingers = [pixel(pose[i]) for i in finger_ids if pose_point_valid(pose[i], .25)]
        if pose_point_valid(pose[wrist_id], .25) and pose_fingers:
            wrist = pixel(pose[wrist_id])
            fingers = pose_fingers
        elif hand is not None and len(hand.landmarks) == 21:
            points = [hand.landmarks[i] for i in (0, 5, 9, 13, 17)]
            if not all(math.isfinite(p.x) and math.isfinite(p.y) and 0 <= p.x <= 1 and 0 <= p.y <= 1 for p in points):
                return None
            wrist = pixel(points[0])
            fingers = [pixel(p) for p in points[1:]]
        else:
            return None
        tip = tuple(sum(p[axis] for p in fingers) / len(fingers) for axis in (0, 1))
        dx, dy = (tip[0] - wrist[0]) / scale, (tip[1] - wrist[1]) / scale
        # 손가락이 위를 향한 합장 자세. 손 모델이 겹침을 놓치면 Pose 손목·손가락으로 대체한다.
        if dy > -.045 or abs(dx) > max(.15, abs(dy) * 1.2):
            return None
        palms[side] = tuple(((wrist[axis] + tip[axis]) / 2 - center[axis]) / scale for axis in (0, 1))
        wrists[side] = tuple((wrist[axis] - center[axis]) / scale for axis in (0, 1))
    if math.dist(palms["left"], palms["right"]) > .40 or math.dist(wrists["left"], wrists["right"]) > .55:
        return None
    if any(abs(p[0]) > .65 or not -.9 <= p[1] <= .9 for p in palms.values()):
        return None
    # 움직임은 손목 차이로 측정해 손가락/손 모델의 표시 전환을 비비기로 세지 않는다.
    return PrayerObservation(wrists["left"], wrists["right"])


class PalmRubDetector:
    def __init__(self):
        self.history = deque()
        self.filtered = None
        self.last_at = self.last_move_at = None

    def update(self, at, observation):
        if observation is None:
            return False
        if self.last_at is not None and at - self.last_at > RUB_GRACE_SECONDS:
            self.history.clear()
            self.filtered = None
        relative = tuple(a - b for a, b in zip(observation.left, observation.right))
        alpha = 1. if self.last_at is None else 1 - math.exp(-max(0., at - self.last_at) / .06)
        self.filtered = relative if self.filtered is None else tuple(a + alpha * (b - a) for a, b in zip(self.filtered, relative))
        self.last_at = at
        if not self.history or math.dist(self.filtered, self.history[-1][1]) >= .012:
            self.history.append((at, self.filtered))
            self.last_move_at = at
        while self.history and at - self.history[0][0] > .8:
            self.history.popleft()
        if len(self.history) < 4 or self.last_move_at is None or at - self.last_move_at > .2:
            return False
        points = [p for _, p in self.history]
        vectors = [tuple(b - a for a, b in zip(first, second)) for first, second in zip(points, points[1:])]
        path = sum(math.hypot(*v) for v in vectors)
        span = max(math.dist(a, b) for a in points for b in points)
        reversed_motion = any(sum(a * b for a, b in zip(first, second)) < 0 for first, second in zip(vectors, vectors[1:]))
        return path >= .14 and span >= .045 and reversed_motion


class PlayerRevival:
    def __init__(self):
        self.used = self.active = self.rubbing = self.prayer = False
        self.progress = 0.
        self.started_at = self.last_at = self.last_rub_at = self.resumed_at = None
        self.detector = PalmRubDetector()

    def begin(self, now):
        if self.used:
            return False
        self.used = self.active = True
        self.started_at = now
        return True

    def remaining(self, now):
        if self.started_at is None:
            return DOWN_COUNT_SECONDS
        return max(0., min(DOWN_COUNT_SECONDS, self.started_at + DOWN_COUNT_SECONDS - now))

    def countdown(self, now):
        return math.ceil(self.remaining(now))

    def expire(self, now):
        if not self.active or self.remaining(now) > 0:
            return False
        self.active = self.rubbing = self.prayer = False
        return True

    def observe(self, at, observation=None, *, demo_rubbing=None):
        if (not self.active or not math.isfinite(at) or at < self.started_at
                or self.remaining(at) <= 0
                or self.last_at is not None and at <= self.last_at):
            return False
        gap = 0. if self.last_at is None else at - self.last_at
        previous_rubbing = self.rubbing
        if gap > SAMPLE_MAX_GAP:
            self.progress = 0.
            self.detector = PalmRubDetector()
            previous_rubbing = False
        self.last_at = at
        self.prayer = observation is not None if demo_rubbing is None else bool(demo_rubbing)
        self.rubbing = self.detector.update(at, observation) if demo_rubbing is None else bool(demo_rubbing)
        if self.rubbing:
            if self.last_rub_at is not None and at - self.last_rub_at > RUB_GRACE_SECONDS:
                self.progress = 0.
                previous_rubbing = False
            if previous_rubbing:
                self.progress = min(RUB_SECONDS, self.progress + gap)
            self.last_rub_at = at
        elif self.last_rub_at is None or at - self.last_rub_at > RUB_GRACE_SECONDS:
            self.progress = 0.
        return self.progress >= RUB_SECONDS - 1e-9

    def finish(self, now):
        self.active = self.rubbing = False
        self.resumed_at = now

    def fight_visible(self, now):
        return self.resumed_at is not None and 0 <= now - self.resumed_at < 1.
