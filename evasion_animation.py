"""동작 종류·방향의 인식 신호로 재생하는 고정 더킹·위빙 애니메이션.

웹캠 좌표·숙인 깊이·이동 속도를 읽지 않는다. 방어 판정에도 관여하지 않는다.
"""

from dataclasses import dataclass
import math


EVASION_PLAYBACK_RATE = 4 / 3
DUCK_PEAK = .22 / EVASION_PLAYBACK_RATE
DUCK_SECONDS = .62 / EVASION_PLAYBACK_RATE
WEAVE_SECONDS = .88 / EVASION_PLAYBACK_RATE
WEAVE_ENTER = WEAVE_SECONDS * .18
WEAVE_CENTER = WEAVE_SECONDS * .48
WEAVE_EXIT = WEAVE_SECONDS * .78
REARM_SECONDS = .10


@dataclass(frozen=True)
class MotionKey:
    time: float
    position: tuple
    velocity: tuple = (0, 0, 0)
    acceleration: tuple = (0, 0, 0)


def interpolate(start, end, time):
    """양 끝의 위치·속도·가속도를 일치시키는 5차 보간."""
    duration = end.time - start.time
    u = max(0, min(1, (time - start.time) / duration))
    position, velocity, acceleration = [], [], []
    for index in range(3):
        c0 = start.position[index]
        c1 = start.velocity[index] * duration
        c2 = start.acceleration[index] * duration * duration / 2
        d = end.position[index] - c0 - c1 - c2
        e = end.velocity[index] * duration - c1 - 2 * c2
        f = end.acceleration[index] * duration * duration - 2 * c2
        c3, c4, c5 = 10 * d - 4 * e + f / 2, -15 * d + 7 * e - f, 6 * d - 3 * e + f / 2
        position.append(c0 + u * (c1 + u * (c2 + u * (c3 + u * (c4 + u * c5)))))
        velocity.append((c1 + u * (2 * c2 + u * (3 * c3 + u * (4 * c4 + u * 5 * c5)))) / duration)
        acceleration.append((2 * c2 + u * (6 * c3 + u * (12 * c4 + u * 20 * c5))) / duration ** 2)
    return tuple(position), tuple(velocity), tuple(acceleration)


@dataclass(frozen=True)
class EvasionPose:
    lateral: float = 0
    duck: float = 0
    roll: float = 0
    kind: str | None = None
    side: str | None = None
    active: bool = False


class PresetEvasion:
    def __init__(self):
        self.started_at = None
        self.kind = self.side = None
        self.initial = EvasionPose()
        self.latched = None
        self.neutral_since = None
        self.last_at = None
        self.last_pose = EvasionPose()
        self.keys = ()

    def make_keys(self, now, initial, velocity, acceleration):
        direction = -1 if self.side == "left" else 1
        first = MotionKey(0, (initial.lateral, initial.duck, initial.roll), velocity, acceleration)
        finish = MotionKey(DUCK_SECONDS if self.kind == "duck" else WEAVE_SECONDS, (0, 0, 0))
        if self.kind == "duck":
            peak = MotionKey(DUCK_PEAK, (direction * .33, .36, direction * 2.2),
                             acceleration=tuple(a * EVASION_PLAYBACK_RATE ** 2 for a in
                                                (-direction * 7.5, -8.2, -direction * 50)))
            return first, peak, finish
        center = MotionKey(WEAVE_CENTER, (0, .42, 0),
                           (direction * 1.90 * EVASION_PLAYBACK_RATE, 0, direction * 12 * EVASION_PLAYBACK_RATE),
                           (0, -7.1 * EVASION_PLAYBACK_RATE ** 2, 0))
        destination = MotionKey(WEAVE_EXIT, (direction * .32, .22, direction * 2),
                                (0, -.85 * EVASION_PLAYBACK_RATE, 0),
                                (-direction * 11 * EVASION_PLAYBACK_RATE ** 2, 0,
                                 -direction * 70 * EVASION_PLAYBACK_RATE ** 2))
        if initial.active and initial.kind == "duck":
            remaining = DUCK_SECONDS - (now - self.started_at)
            if remaining <= .14 / EVASION_PLAYBACK_RATE:
                # 복귀가 거의 끝났을 때는 남은 궤적을 이어 자세가 위로 튀지 않게 한다.
                return first, MotionKey(remaining, (0, 0, 0)), center, destination, finish
            # 진행 중인 더킹의 관성을 짧게 정리한 뒤 중앙 통과로 이어 간다.
            limits = ((-.40, .40), (0, .46), (-2.8, 2.8))
            settle = tuple(max(low, min(high, value + speed * .06 / EVASION_PLAYBACK_RATE))
                           for value, speed, (low, high) in zip(first.position, velocity, limits))
            return first, MotionKey(.14 / EVASION_PLAYBACK_RATE, settle), center, destination, finish
        origin = MotionKey(WEAVE_ENTER, (-direction * .32, .22, -direction * 2),
                           (0, .85 * EVASION_PLAYBACK_RATE, 0),
                           (direction * 11 * EVASION_PLAYBACK_RATE ** 2, 0,
                            direction * 70 * EVASION_PLAYBACK_RATE ** 2))
        return first, origin, center, destination, finish

    def sample(self, now):
        return self.kinematics(now)[0]

    def kinematics(self, now):
        if self.started_at is None or not self.keys:
            return EvasionPose(), (0, 0, 0), (0, 0, 0)
        seconds = DUCK_SECONDS if self.kind == "duck" else WEAVE_SECONDS
        age = now - self.started_at
        if age < 0 or age >= seconds:
            return EvasionPose(), (0, 0, 0), (0, 0, 0)
        for start, end in zip(self.keys, self.keys[1:]):
            if age <= end.time:
                values, velocity, acceleration = interpolate(start, end, age)
                return EvasionPose(*values, self.kind, self.side, True), velocity, acceleration
        return EvasionPose(), (0, 0, 0), (0, 0, 0)

    def update(self, now, dodge):
        if not math.isfinite(now):
            raise ValueError("animation timestamp must be finite")
        if self.last_at is not None and now <= self.last_at:
            return self.last_pose
        current = self.sample(now)
        signal = None
        if dodge.tracked and dodge.calibration >= 1:
            if dodge.weaving and dodge.weave_origin in ("left", "right"):
                signal = ("weave", "right" if dodge.weave_origin == "left" else "left")
            elif dodge.active and dodge.state in ("LEFT", "RIGHT"):
                signal = ("duck", dodge.state.lower())
        if signal is None:
            self.neutral_since = now if self.neutral_since is None else self.neutral_since
            if now - self.neutral_since >= REARM_SECONDS:
                self.latched = None
        else:
            # 1프레임의 인식 끊김은 같은 자세를 새 동작으로 반복 재생하지 않는다.
            if self.neutral_since is not None and now - self.neutral_since >= REARM_SECONDS:
                self.latched = None
            self.neutral_since = None
            if signal != self.latched:
                self.latched = signal
                if not current.active or current.kind == "duck" and signal[0] == "weave":
                    _, velocity, acceleration = self.kinematics(now)
                    self.initial = current
                    self.kind, self.side = signal
                    self.keys = self.make_keys(now, current, velocity, acceleration)
                    self.started_at = now
                    current = self.sample(now)
                # 재생 중 들어온 다른 더킹은 나중에 밀려 나오지 않게 버린다.
        self.last_at, self.last_pose = now, current
        return current
