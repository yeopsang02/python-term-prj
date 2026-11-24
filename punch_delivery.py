"""촬영 시각과 인식 완료 시각을 구분해 이미 인식된 펀치를 게임에 전달한다."""

from dataclasses import dataclass
import math

from punch_detector import PunchEvent, PUNCH_KINDS


@dataclass(frozen=True)
class PunchDelivery:
    event: PunchEvent
    recognized_at: float


@dataclass(frozen=True)
class PunchDispatch:
    hit: bool
    reason: str


def dispatch_punch(session, delivery, now, started_at, hp, max_queue_age=.75):
    event = delivery.event
    if not all(math.isfinite(v) for v in (event.timestamp, delivery.recognized_at, now)):
        return PunchDispatch(False, "invalid_time")
    if started_at is None:
        return PunchDispatch(False, "not_started")
    if hp <= 0:
        return PunchDispatch(False, "game_over")
    if event.timestamp < started_at:
        return PunchDispatch(False, "before_start")
    # 모델 처리에 걸린 시간은 큐 대기 시간이 아니다. 영상 화면의 최신 여부도 무관하다.
    if now - delivery.recognized_at > max_queue_age:
        return PunchDispatch(False, "queue_expired")
    if event.side not in session.hits:
        return PunchDispatch(False, "invalid_side")
    if event.kind not in PUNCH_KINDS:
        return PunchDispatch(False, "invalid_kind")
    returns_before = session.returns[event.side]
    if session.consume(event):
        return PunchDispatch(True, "hit")
    if session.returns[event.side] > returns_before:
        return PunchDispatch(False, "returned")
    return PunchDispatch(False, "duplicate_or_unmatched")
