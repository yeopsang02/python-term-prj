"""양손이 얼굴 가까이 올라온 가드 자세를 같은 영상 프레임에서 판정한다."""

from dataclasses import dataclass
import math

from punch_features import pose_point_valid


@dataclass(frozen=True)
class GuardStatus:
    timestamp: float
    tracked: bool
    left: bool = False
    right: bool = False

    @property
    def active(self):
        return self.tracked and self.left and self.right


def guard_status(now, pose, hands, observations, width, height):
    if len(pose) < 25 or not all(pose_point_valid(pose[i]) for i in (11, 12)):
        return GuardStatus(now, False)
    if pose_point_valid(pose[0]):
        face_x, face_y = pose[0].x * width, pose[0].y * height
    elif all(pose_point_valid(pose[i]) for i in (7, 8)):
        face_x = (pose[7].x + pose[8].x) * width / 2
        face_y = (pose[7].y + pose[8].y) * height / 2
    else:
        return GuardStatus(now, False)
    scale = math.hypot((pose[11].x - pose[12].x) * width, (pose[11].y - pose[12].y) * height)
    if scale < 20:
        return GuardStatus(now, False)
    covered = {}
    for side, wrist_index in (("left", 15), ("right", 16)):
        hand = hands.get(side)
        wrist = hand.landmarks[0] if hand else pose[wrist_index]
        # 손 검출이 없어도 보이는 Pose 손목으로 자세를 판단한다.
        visible = (all(math.isfinite(getattr(wrist, axis)) for axis in ("x", "y"))
                   and 0 <= wrist.x <= 1 and 0 <= wrist.y <= 1
                   and (hand is not None or pose_point_valid(wrist)))
        near = (visible and abs(wrist.x * width - face_x) / scale <= .80
                and -.75 <= (wrist.y * height - face_y) / scale <= .35)
        observation = observations.get(side)
        extended = (observation is not None and observation.arm_tracked
                    and (observation.angle >= 150 or observation.reach >= .96))
        approaches = hand is not None and (hand.scale > .42 or hand.extent > .9)
        covered[side] = near and not extended and not approaches
    # 얼굴과 어깨가 보이지만 손목이 안 보이면 가드하지 않는 상태다.
    return GuardStatus(now, True, bool(covered["left"]), bool(covered["right"]))
