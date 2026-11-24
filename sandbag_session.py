"""게임 집계와 키보드 입력. 카메라·화면 코드와 분리한다."""

from punch_detector import ArmObservation, BilateralPunchDetector
from dodge_detector import DodgeDetector, HeadObservation


class SandbagSession:
    def __init__(self):
        self.hits = {"left": 0, "right": 0}
        self.returns = {"left": 0, "right": 0}
        self.last_cycle = {"left": 0, "right": 0}
        self.pending = {"left": None, "right": None}

    @property
    def total(self):
        return sum(self.hits.values())

    def consume(self, event):
        """검출기가 발행한 새 뻗기만 타격으로 반환한다. 회수는 점수를 올리지 않는다."""
        side = event.side
        if side not in self.hits:
            return False
        if event.phase == "extended" and event.cycle > self.last_cycle[side]:
            self.last_cycle[side] = self.pending[side] = event.cycle
            self.hits[side] += 1
            return True
        if event.phase == "returned" and self.pending[side] == event.cycle:
            self.returns[side] += 1
            self.pending[side] = None
        return False


GUARD = ArmObservation(95, .70, .30, .20, .95)
FULL = ArmObservation(165, .98, .80, .28, .95)


class KeyboardInput:
    """키를 누르면 뻗고 놓으면 회수한다. 실제와 같은 상태 머신을 통과한다."""
    def __init__(self, now):
        self.detector = BilateralPunchDetector()
        self.progress = {"left": 0.0, "right": 0.0}
        self.dodge_detector = DodgeDetector()
        self.head_offset = 0.0
        self.head_drop = 0.0
        self.weave_started = None
        self.weave_origin = None
        self.previous_weave = {"left": False, "right": False}
        for index in range(20):
            self.dodge_detector.update(now - 1.1 + index * .05, HeadObservation(320, 200, y=200))
        # 데모에서는 알려진 합성 자세로 보정 절차만 미리 수행한다.
        warmup = now - 3.0
        for index in range(25):
            self.detector.update(warmup + index * .05, {"left": GUARD, "right": GUARD})
        for arm in self.detector.arms.values():
            arm.request_extension_reference()
        for index in range(18):
            self.detector.update(warmup + 1.25 + index * .05, {"left": FULL, "right": FULL})
        for index in range(15):
            self.detector.update(warmup + 2.15 + index * .05, {"left": GUARD, "right": GUARD})

    def update(self, now, dt, held):
        observations = {}
        for side in self.progress:
            direction = 1 if held.get(side, False) else -1
            self.progress[side] = max(0, min(1, self.progress[side] + direction * dt * 7))
            fraction = self.progress[side]
            observations[side] = ArmObservation(**{
                field: getattr(GUARD, field) + fraction * (getattr(FULL, field) - getattr(GUARD, field))
                for field in ("angle", "reach", "forward", "hand_scale", "fist_score")})
        return self.detector.update(now, observations)

    def update_dodge(self, now, dt, held):
        for side in ("left", "right"):
            pressed = held.get("weave_" + side, False)
            if pressed and not self.previous_weave[side] and self.weave_started is None:
                self.weave_started, self.weave_origin = now, side
            self.previous_weave[side] = pressed
        if self.weave_started is not None:
            elapsed = now - self.weave_started
            sign = 1 if self.weave_origin == "left" else -1
            # 왼/오른 시작 자세 → 아래 중앙 → 반대쪽 아래 → 반대쪽 상승.
            points = ((0, 0, 0), (.22, .28 * sign, 0), (.4, .28 * sign, 0),
                      (.65, .12 * sign, .26), (.9, -.24 * sign, .26), (1.15, -.28 * sign, 0),
                      (1.5, -.28 * sign, 0), (1.7, 0, 0))
            target_x, target_y = 0.0, 0.0
            for a, b in zip(points, points[1:]):
                if a[0] <= elapsed <= b[0]:
                    fraction = (elapsed - a[0]) / (b[0] - a[0])
                    target_x, target_y = (a[i] + fraction * (b[i] - a[i]) for i in (1, 2))
                    break
            if elapsed >= points[-1][0]:
                self.weave_started = None
            self.head_offset, self.head_drop = target_x, target_y
        else:
            direction = int(held.get("left", False)) - int(held.get("right", False))
            target_x, target_y = direction * .28, .24 if direction else 0.0
            step = dt * 3
            self.head_offset += max(-step, min(step, target_x - self.head_offset))
            self.head_drop += max(-step, min(step, target_y - self.head_drop))
        return self.dodge_detector.update(now, HeadObservation(320 + self.head_offset * 200, 200,
                                                              y=200 + self.head_drop * 200))
