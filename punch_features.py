"""MediaPipe 결과를 양팔 상태 머신의 수치 입력으로 바꾼다."""

from dataclasses import dataclass
import math

from punch_detector import ArmObservation


ARM_IDS = {"left": (11, 13, 15), "right": (12, 14, 16)}


def distance(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def angle_at(shoulder, elbow, wrist):
    a = tuple(s - e for s, e in zip(shoulder, elbow))
    b = tuple(w - e for w, e in zip(wrist, elbow))
    denominator = distance(a, (0, 0, 0)) * distance(b, (0, 0, 0))
    if denominator <= 1e-9:
        raise ValueError("zero-length arm")
    cosine = sum(x * y for x, y in zip(a, b)) / denominator
    return math.degrees(math.acos(max(-1.0, min(1.0, cosine))))


def pose_point_valid(point, minimum=0.5):
    return (
        all(math.isfinite(getattr(point, axis)) for axis in ("x", "y", "z"))
        and 0 <= point.x <= 1 and 0 <= point.y <= 1
        and (point.visibility is None or point.visibility >= minimum)
        and (point.presence is None or point.presence >= minimum)
    )


@dataclass(frozen=True)
class HandInfo:
    landmarks: tuple
    gesture: str
    confidence: float
    fist_score: float
    scale: float
    open_hand: bool
    extent: float = 0.0


def associate_hands(pose, result, width, height):
    """같은 원본 영상의 Pose 손목 위치에 손을 연결한다. 화면 좌우는 사용하지 않는다."""
    if len(pose) < 25 or not all(pose_point_valid(pose[i]) for i in (11, 12)):
        return {}
    pixel = lambda point: (point.x * width, point.y * height)
    shoulder_width = distance(pixel(pose[11]), pixel(pose[12]))
    if shoulder_width < 20:
        return {}
    candidates = []
    for index, hand in enumerate(result.hand_landmarks):
        if len(hand) != 21 or not all(math.isfinite(getattr(hand[0], axis)) for axis in ("x", "y")):
            continue
        costs = {side: distance(pixel(hand[0]), pixel(pose[ids[2]])) / shoulder_width
                 for side, ids in ARM_IDS.items() if pose_point_valid(pose[ids[2]], 0.25)}
        if not costs:
            continue
        ranked = sorted(costs, key=costs.get)
        side = ranked[0]
        if costs[side] > 0.65 or len(ranked) == 2 and costs[ranked[1]] - costs[side] < 0.12:
            continue  # 손이 교차하거나 겹쳐 불명확하면 해당 프레임은 제외한다.
        candidates.append((costs[side], side, index, hand))
    associated = {}
    for _, side, index, hand in sorted(candidates, key=lambda item: item[0]):
        if side in associated:
            continue
        categories = result.gestures[index] if index < len(result.gestures) else []
        top = max(categories, key=lambda category: category.score) if categories else None
        fist = max((c.score for c in categories if c.category_name == "Closed_Fist"), default=0.0)
        open_hand = any(c.category_name == "Open_Palm" and c.score >= 0.7 for c in categories)
        scale = distance(pixel(hand[5]), pixel(hand[17])) / shoulder_width
        visible = [pixel(p) for p in hand if math.isfinite(p.x) and math.isfinite(p.y) and 0 <= p.x <= 1 and 0 <= p.y <= 1]
        extent = 0.0
        if len(visible) >= 16:
            extent = math.hypot(max(p[0] for p in visible) - min(p[0] for p in visible),
                                max(p[1] for p in visible) - min(p[1] for p in visible)) / shoulder_width
        associated[side] = HandInfo(tuple(hand), top.category_name if top else "None",
                                    top.score if top else 0.0, fist, scale, open_hand, extent)
    return associated


def extract_observations(pose_result, gesture_result, width, height):
    observations = {"left": None, "right": None}
    if not pose_result.pose_landmarks:
        return observations, {}, ()
    pose = tuple(pose_result.pose_landmarks[0])
    world = pose_result.pose_world_landmarks[0] if pose_result.pose_world_landmarks else ()
    if len(pose) < 25:
        return observations, {}, ()
    hands = associate_hands(pose, gesture_result, width, height)
    pixel = lambda point: (point.x * width, point.y * height)
    shoulder_width = distance(pixel(pose[11]), pixel(pose[12]))
    if shoulder_width < 20:
        return observations, hands, pose
    center_x = (pose[11].x + pose[12].x) * width / 2
    center_y = (pose[11].y + pose[12].y) * height / 2
    axis_x = ((pose[11].x - pose[12].x) * width / shoulder_width,
              (pose[11].y - pose[12].y) * height / shoulder_width)
    axis_sign = 1 if axis_x[0] >= 0 else -1
    axis_y = (-axis_x[1] * axis_sign, axis_x[0] * axis_sign)
    for side, indices in ARM_IDS.items():
        hand = hands.get(side)
        # 손 모델이 같은 손목을 확인한 경우에만 팔꿈치·손목의 낮은 신뢰도를 허용한다.
        minimum = 0.25 if side in hands else 0.5
        if not pose_point_valid(pose[indices[0]]):
            continue
        tracked = len(world) >= 25 and all(pose_point_valid(pose[i], minimum) for i in indices[1:])
        angle, reach, forward = 0.0, 0.0, 0.0
        if tracked:
            points = [tuple(getattr(world[i], axis) for axis in ("x", "y", "z")) for i in indices]
            tracked = all(math.isfinite(value) for point in points for value in point)
            if tracked:
                shoulder, elbow, wrist = points
                length = distance(shoulder, elbow) + distance(elbow, wrist)
                try:
                    angle = angle_at(shoulder, elbow, wrist)
                    reach = min(1.0, distance(shoulder, wrist) / length)
                    forward = (shoulder[2] - wrist[2]) / length
                except (ValueError, ZeroDivisionError):
                    tracked = False
        if not tracked and (hand is None or hand.scale <= 0 or hand.extent <= 0):
            continue
        wrist_y = hand.landmarks[0].y if hand is not None else pose[indices[2]].y
        relative_height = (wrist_y - pose[indices[0]].y) * height / shoulder_width
        wrist = hand.landmarks[0] if hand is not None else pose[indices[2]]
        motion_x = motion_y = None
        if (all(pose_point_valid(pose[i]) for i in (11, 12)) and abs(axis_x[0]) * shoulder_width >= 15
                and (hand is not None or pose_point_valid(wrist, minimum))):
            relative = ((wrist.x * width - center_x) / shoulder_width,
                        (wrist.y * height - center_y) / shoulder_width)
            motion_x = sum(a * b for a, b in zip(relative, axis_x))
            motion_y = sum(a * b for a, b in zip(relative, axis_y))
        observations[side] = ArmObservation(
            angle=angle,
            reach=reach, forward=forward,
            hand_scale=hand.scale if hand else 0.0,
            fist_score=hand.fist_score if hand else 0.0,
            attack_band=-1.6 <= relative_height <= 0.4,
            open_hand=hand.open_hand if hand else False,
            hand_extent=hand.extent if hand else 0.0,
            arm_tracked=tracked,
            wrist_x=motion_x, wrist_y=motion_y,
        )
    return observations, hands, pose
