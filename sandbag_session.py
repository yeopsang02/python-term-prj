"""게임 집계와 키보드 입력. 카메라·화면 코드와 분리한다."""

from dataclasses import replace

from punch_detector import ArmObservation, BilateralPunchDetector, PUNCH_KINDS
from dodge_detector import DodgeDetector, HeadObservation
from special_move import SpecialMove
from groggy_recovery import GroggyRecovery
from player_revival import PlayerRevival


OPPONENT_MAX_HP = 100
PUNCH_DAMAGE = {"straight": 5, "hook": 10, "uppercut": 10}
COUNTER_DAMAGE = 5
COUNTER_SECONDS = 1.2


class SandbagSession:
    def __init__(self):
        self.opponent_hp = OPPONENT_MAX_HP
        self.last_attempt_at = float("-inf")
        self.counter_at = None
        self.counter_hits = 0
        self.opponent_evades = 0
        self.hits = {"left": 0, "right": 0}
        self.returns = {"left": 0, "right": 0}
        self.last_cycle = {"left": 0, "right": 0}
        self.pending = {"left": None, "right": None}
        self.pending_kind = {"left": None, "right": None}
        self.by_kind = {side: {kind: 0 for kind in PUNCH_KINDS} for side in self.hits}
        self.special = SpecialMove()
        self.groggy = GroggyRecovery()
        self.player_revival = PlayerRevival()

    @property
    def total(self):
        return sum(self.hits.values())

    @property
    def opponent_defeated(self):
        return self.opponent_hp == 0

    def record_defense(self, result):
        self.special.record_defense(result)
        if result.evaded:
            self.counter_at = result.impact_at

    def special_hit(self, side, kind, now):
        """취소되지 않은 자동 콤보의 접촉을 검출기 사이클과 분리해 집계한다."""
        if not self.special.active or self.opponent_defeated:
            return 0
        before = self.opponent_hp
        self.hits[side] += 1
        self.by_kind[side][kind] += 1
        self.last_attempt_at = max(self.last_attempt_at, now)
        self.opponent_hp = max(0, before - PUNCH_DAMAGE[kind])
        return before - self.opponent_hp

    def counter_open(self, timestamp):
        return self.counter_at is not None and self.counter_at < timestamp < self.counter_at + COUNTER_SECONDS

    def consume(self, event, *, opponent_evading=False):
        """검출기가 발행한 새 뻗기만 타격으로 반환한다. 회수는 점수를 올리지 않는다."""
        side = event.side
        if side not in self.hits:
            return False
        if event.kind not in PUNCH_KINDS:
            return False
        if event.phase == "extended" and (self.player_revival.active or self.groggy.active
                                          or self.special.active or self.special.blocks(event.timestamp)):
            return False
        if (event.phase == "extended" and not self.opponent_defeated
                and event.timestamp > self.last_attempt_at and event.cycle > self.last_cycle[side]):
            self.last_attempt_at = event.timestamp
            self.last_cycle[side] = event.cycle
            if opponent_evading:
                self.opponent_evades += 1
                return False
            self.pending[side] = event.cycle
            self.hits[side] += 1
            self.by_kind[side][event.kind] += 1
            self.pending_kind[side] = event.kind
            damage = PUNCH_DAMAGE[event.kind]
            if self.counter_open(event.timestamp):
                damage += COUNTER_DAMAGE
                self.counter_at = None
                self.counter_hits += 1
            self.opponent_hp = max(0, self.opponent_hp - damage)
            return True
        if event.phase == "returned" and self.pending[side] == event.cycle and self.pending_kind[side] == event.kind:
            self.returns[side] += 1
            self.pending[side] = None
            self.pending_kind[side] = None
        return False


GUARD = ArmObservation(95, .70, .30, .20, .95)
FULL = ArmObservation(165, .98, .80, .28, .95)


class KeyboardInput:
    """키를 누르면 뻗고 놓으면 회수한다. 실제와 같은 상태 머신을 통과한다."""
    def __init__(self, now):
        self.detector = BilateralPunchDetector()
        self.progress = {"left": 0.0, "right": 0.0}
        self.kinds = {"left": "straight", "right": "straight"}
        self.dodge_detector = DodgeDetector()
        self.head_offset = 0.0
        self.head_drop = 0.0
        for index in range(20):
            self.dodge_detector.update(now - 1.1 + index * .05, HeadObservation(320, 200, y=200, frame_height=480))
        # 데모에서는 알려진 합성 자세로 보정 절차만 미리 수행한다.
        warmup = now - 3.0
        for index in range(25):
            self.detector.update(warmup + index * .05, {side: self.pose(side, "straight", 0) for side in self.progress})
        for arm in self.detector.arms.values():
            arm.request_extension_reference()
        for index in range(18):
            self.detector.update(warmup + 1.25 + index * .05, {side: self.pose(side, "straight", 1) for side in self.progress})
        for index in range(15):
            self.detector.update(warmup + 2.15 + index * .05, {side: self.pose(side, "straight", 0) for side in self.progress})

    @staticmethod
    def pose(side, kind, fraction):
        sign = 1 if side == "left" else -1
        x, y = sign * .45, -.45
        if kind == "straight":
            observation = ArmObservation(**{field: getattr(GUARD, field) + fraction * (getattr(FULL, field) - getattr(GUARD, field))
                                             for field in ("angle", "reach", "forward", "hand_scale", "fist_score")})
        else:
            observation = GUARD
            if kind == "hook":
                x -= sign * .55 * fraction
            else:
                # 내 쪽 아래에서 반대편 위로 손목이 대각선을 그린다.
                sweep = max(0, (fraction - .3) / .7)
                x -= sign * .65 * sweep
                y += .25 * min(1, fraction / .3) - .65 * sweep
        return replace(observation, wrist_x=x, wrist_y=y)

    def update(self, now, dt, held, *, suppress_attack=False):
        if suppress_attack:
            held = {}
        observations = {}
        for side in self.progress:
            requested = ("uppercut" if held.get(side + "_uppercut") else "hook" if held.get(side + "_hook") else
                         "straight" if held.get(side, False) else None)
            if requested and self.progress[side] == 0 and self.detector.arms[side].state == "READY":
                self.kinds[side] = requested
            direction = 1 if requested == self.kinds[side] else -1
            self.progress[side] = max(0, min(1, self.progress[side] + direction * dt * 7))
            fraction = self.progress[side]
            observations[side] = self.pose(side, self.kinds[side], fraction)
        return self.detector.update(now, observations, suppress_attack=suppress_attack)

    def update_dodge(self, now, dt, held):
        direction = int(held.get("left", False)) - int(held.get("right", False))
        target = direction * .38
        step = dt * 3
        self.head_offset += max(-step, min(step, target - self.head_offset))
        target_drop = .22 if held.get("down", False) else 0.0
        self.head_drop += max(-step, min(step, target_drop - self.head_drop))
        return self.dodge_detector.update(now, HeadObservation(320 + self.head_offset * 200, 200,
                                                              y=200 + self.head_drop * 200, frame_height=480))
