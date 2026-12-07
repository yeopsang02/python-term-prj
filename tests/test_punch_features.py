"""모델 결과의 손 출력 순서와 화면 좌우에 영향을 받지 않는지 확인한다."""

from types import SimpleNamespace as Item
import copy
import math
import unittest

from punch_features import angle_at, associate_hands, extract_observations
from special_move import left_v_sign


def point(x=0.5, y=0.5, z=0.0, visibility=0.99):
    return Item(x=x, y=y, z=z, visibility=visibility, presence=0.99)


def pose_fixture():
    pose = [point() for _ in range(33)]
    for index, (x, y) in {11: (.65, .5), 12: (.35, .5), 13: (.72, .7),
                          14: (.28, .7), 15: (.75, .3), 16: (.25, .3)}.items():
        pose[index] = point(x, y)
    world = [point(p.x, p.y, p.z) for p in pose]
    return pose, Item(pose_landmarks=[pose], pose_world_landmarks=[world])


def hand_at(x, y):
    hand = [point(x, y) for _ in range(21)]
    hand[5], hand[17] = point(x + .02, y), point(x - .02, y)
    return hand


def gesture_fixture(hands, scores):
    return Item(hand_landmarks=hands,
                gestures=[[Item(category_name="Closed_Fist", score=score)] for score in scores])


class FeatureTests(unittest.TestCase):
    def test_victory_uses_anatomical_left_hand_with_reordered_results_and_mirroring(self):
        for mirrored in (False, True):
            for left_first in (False, True):
                with self.subTest(mirrored=mirrored, left_first=left_first):
                    pose, _ = pose_fixture()
                    order = ("left", "right") if left_first else ("right", "left")
                    wrists = {"left": pose[15], "right": pose[16]}
                    hands = [hand_at(wrists[side].x, wrists[side].y) for side in order]
                    result = Item(hand_landmarks=hands, gestures=[
                        [Item(category_name="Victory" if side == "left" else "Closed_Fist", score=.9)]
                        for side in order])
                    if mirrored:
                        for landmark in pose + [p for hand in hands for p in hand]:
                            landmark.x = 1 - landmark.x
                    self.assertTrue(left_v_sign(associate_hands(pose, result, 640, 480)))

    def transformed_motion(self, transform):
        _, pose = pose_fixture()
        gesture = gesture_fixture([hand_at(.75, .3)], [.95])
        before = extract_observations(pose, gesture, 640, 480)[0]["left"]
        pose, gesture = copy.deepcopy(pose), copy.deepcopy(gesture)
        for point in pose.pose_landmarks[0] + gesture.hand_landmarks[0]:
            point.x, point.y = transform(point.x, point.y)
        after = extract_observations(pose, gesture, 640, 480)[0]["left"]
        self.assertTrue(before.has_motion and after.has_motion)
        self.assertAlmostEqual(before.wrist_x, after.wrist_x)
        self.assertAlmostEqual(before.wrist_y, after.wrist_y)

    def test_body_translation_does_not_create_relative_punch_motion(self):
        self.transformed_motion(lambda x, y: (x + .05, y + .04))

    def test_body_crouch_does_not_create_uppercut_motion(self):
        self.transformed_motion(lambda x, y: (x, y + .18))

    def test_camera_scale_change_preserves_torso_relative_coordinates(self):
        self.transformed_motion(lambda x, y: (.5 + (x - .5) * .8, .5 + (y - .5) * .8))

    def test_mirrored_axis_preserves_anatomical_motion_coordinates(self):
        self.transformed_motion(lambda x, y: (1 - x, y))

    def test_shoulder_roll_preserves_body_relative_coordinates(self):
        def rotate(x, y):
            px, py = (x - .5) * 640, (y - .5) * 480
            return (.5 + (px * math.cos(.1) - py * math.sin(.1)) / 640,
                    .5 + (px * math.sin(.1) + py * math.cos(.1)) / 480)
        self.transformed_motion(rotate)

    def test_missing_opposite_shoulder_disables_motion_coordinates(self):
        _, pose = pose_fixture()
        pose.pose_landmarks[0][12].visibility = .1
        observation = extract_observations(pose, gesture_fixture([], []), 640, 480)[0]["left"]
        self.assertIsNotNone(observation)
        self.assertFalse(observation.has_motion)

    def test_swapped_model_output_order_keeps_actual_arm_association(self):
        pose, _ = pose_fixture()
        result = gesture_fixture([hand_at(.25, .3), hand_at(.75, .3)], [.6, .9])
        hands = associate_hands(pose, result, 640, 480)
        self.assertEqual(hands["left"].fist_score, .9)
        self.assertEqual(hands["right"].fist_score, .6)

    def test_ambiguous_overlapping_wrists_are_not_assigned(self):
        pose, _ = pose_fixture()
        pose[15], pose[16] = point(.49, .3), point(.51, .3)
        result = gesture_fixture([hand_at(.5, .3)], [.9])
        self.assertEqual(associate_hands(pose, result, 640, 480), {})

    def test_each_hand_is_assigned_to_only_one_arm(self):
        pose, _ = pose_fixture()
        result = gesture_fixture([hand_at(.75, .3)], [.9])
        hands = associate_hands(pose, result, 640, 480)
        self.assertEqual(list(hands), ["left"])

    def test_visible_hand_survives_occluded_elbow_as_hand_only_input(self):
        pose, result = pose_fixture()
        pose[13].visibility = .1
        hands = gesture_fixture([hand_at(.75, .3), hand_at(.25, .3)], [.9, .9])
        observations, _, _ = extract_observations(result, hands, 640, 480)
        self.assertIsNotNone(observations["left"])
        self.assertFalse(observations["left"].arm_tracked)
        self.assertGreater(observations["left"].hand_extent, 0)
        self.assertIsNotNone(observations["right"])

    def test_occluded_elbow_without_hand_produces_no_input(self):
        pose, result = pose_fixture()
        pose[13].visibility = .1
        observations, _, _ = extract_observations(result, gesture_fixture([], []), 640, 480)
        self.assertIsNone(observations["left"])

    def test_hand_only_input_without_world_landmarks(self):
        _, result = pose_fixture()
        result.pose_world_landmarks = []
        observations, _, _ = extract_observations(result, gesture_fixture([hand_at(.75, .3)], [.9]), 640, 480)
        self.assertTrue(observations["left"].valid())
        self.assertFalse(observations["left"].arm_tracked)

    def test_empty_model_results_produce_no_observations(self):
        pose = Item(pose_landmarks=[], pose_world_landmarks=[])
        observations, hands, landmarks = extract_observations(pose, gesture_fixture([], []), 640, 480)
        self.assertEqual(observations, {"left": None, "right": None})
        self.assertEqual(hands, {})
        self.assertEqual(landmarks, ())

    def test_zero_length_arm_is_rejected(self):
        _, pose = pose_fixture()
        for index in (11, 13, 15):
            pose.pose_world_landmarks[0][index] = point(0, 0, 0)
        observations, _, _ = extract_observations(pose, gesture_fixture([], []), 640, 480)
        self.assertIsNone(observations["left"])

    def test_3d_angle_geometry(self):
        self.assertAlmostEqual(angle_at((0, 0, 0), (1, 0, 0), (2, 0, 0)), 180)
        self.assertAlmostEqual(angle_at((0, 0, 0), (1, 0, 0), (1, 1, 0)), 90)
        with self.assertRaises(ValueError):
            angle_at((0, 0, 0), (0, 0, 0), (1, 0, 0))


if __name__ == "__main__":
    unittest.main()
