"""시점, 손 좌우와 동작 연결을 검사한다. 렌더링은 경기 판정을 바꾸지 않는다."""

from dataclasses import replace
import math
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import pygame

from arena_scene import (ArenaCamera, ArenaMotion, ArenaScene, Mesh, FOREARM_LENGTH, UPPER_ARM_LENGTH,
                         ANKLE_RISE, LOWER_LEG_LENGTH, SPINE_LENGTH, UPPER_LEG_LENGTH,
                         add, bend_arm, dot, fighter_pose, rotate_y, sub, unit)
from boxing_scene import BoxingAnimation
from defense_practice import DefensePractice
from dodge_detector import DodgeDetector
from guard_detector import GuardStatus
from opponent_face import OpponentFace
from evasion_animation import DUCK_SECONDS, WEAVE_SECONDS, PresetEvasion
from punch_animation import PunchPose, PresetPunch


class ArenaPoseTests(unittest.TestCase):
    def test_rapid_same_hand_technique_changes_start_from_the_current_pose(self):
        for previous in ("straight", "hook", "uppercut"):
            for current in ("straight", "hook", "uppercut"):
                clip = PresetPunch("left")
                clip.confirm(10, previous)
                before = fighter_pose(player=True, now=10.25,
                                      punches={"left": clip.sample(10.25), "right": PunchPose()})
                clip.confirm(10.25, current)
                after = fighter_pose(player=True, now=10.25,
                                     punches={"left": clip.sample(10.25), "right": PunchPose()})
                for field in ("hands", "elbows", "shoulders"):
                    for hand in ("left", "right"):
                        self.assertLess(math.dist(getattr(before, field)[hand], getattr(after, field)[hand]), 1e-8)
                self.assertAlmostEqual(before.chest_yaw, after.chest_yaw)

    def test_glove_orientation_follows_wrist_and_remains_orthonormal(self):
        for player in (True, False):
            for kind in ("straight", "hook", "uppercut"):
                for step in range(11):
                    pose = fighter_pose(player=player, now=0, extension=step / 10, kind=kind)
                    for hand in ("left", "right"):
                        right, up, forward = pose.glove_frames[hand]
                        self.assertAlmostEqual(dot(forward, unit(sub(pose.hands[hand], pose.elbows[hand]))), 1)
                        for axis in (right, up, forward):
                            self.assertAlmostEqual(dot(axis, axis), 1)
                        for a, b in ((right, up), (up, forward), (forward, right)):
                            self.assertAlmostEqual(dot(a, b), 0)

    def test_contact_and_recovery_do_not_pop_the_elbow_for_either_fighter(self):
        for player in (True, False):
            for kind in ("straight", "hook", "uppercut"):
                before = fighter_pose(player=player, now=0, extension=1, kind=kind)
                after = fighter_pose(player=player, now=0, extension=1, kind=kind, recovering=True)
                for hand in ("left", "right"):
                    self.assertLess(math.dist(before.elbows[hand], after.elbows[hand]), 1e-8)
                    self.assertLess(math.dist(before.hands[hand], after.hands[hand]), 1e-8)

    def test_reused_shape_geometry_does_not_move_other_fighters_or_change_shading(self):
        first, second = Mesh(), Mesh()
        first.ellipsoid((0, 0, 0), (.1, .2, .15), (170, 130, 100), 8, 4)
        original = tuple(first.faces)
        second.ellipsoid((.7, 1.3, -.4), (.1, .2, .15), (170, 130, 100), 8, 4)
        self.assertEqual(tuple(first.faces), original)
        for (points_a, color_a), (points_b, color_b) in zip(first.faces, second.faces):
            self.assertEqual(color_a, color_b)
            for a, b in zip(points_a, points_b):
                for value, expected in zip(sub(b, a), (.7, 1.3, -.4)):
                    self.assertAlmostEqual(value, expected)

    def test_spine_and_legs_keep_length_and_feet_stay_planted_during_evasion(self):
        neutral = fighter_pose(player=True, now=0)
        for kind in ("duck", "weave"):
            for side in ("left", "right"):
                motion = PresetEvasion()
                status = replace(DodgeDetector().snapshot(), tracked=True, calibration=1, active=True,
                                 state=side.upper(), weaving=kind == "weave", weave_origin=side)
                motion.update(0, status)
                duration = DUCK_SECONDS if kind == "duck" else WEAVE_SECONDS
                for frame in range(math.ceil(duration * 60) + 2):
                    evasion = motion.sample(frame / 60)
                    pose = fighter_pose(player=True, now=frame / 60, lateral=evasion.lateral, duck=evasion.duck)
                    self.assertAlmostEqual(math.dist(pose.hip, pose.chest), SPINE_LENGTH)
                    for hand, sign in (("left", -1), ("right", 1)):
                        root = add(pose.hip, rotate_y((sign * .14, -.04, 0), pose.hip_yaw))
                        self.assertAlmostEqual(math.dist(root, pose.knees[hand]), UPPER_LEG_LENGTH)
                        self.assertAlmostEqual(math.dist(pose.knees[hand], pose.ankles[hand]), LOWER_LEG_LENGTH)
                        self.assertEqual(pose.feet[hand], neutral.feet[hand])
                        self.assertLess(math.dist(pose.ankles[hand], add(pose.feet[hand], (0, ANKLE_RISE, 0))), 1e-8)

    def test_finished_punch_kinds_share_the_same_neutral_guard(self):
        for player in (True, False):
            for side in ("left", "right"):
                neutral = fighter_pose(player=player, now=0, side=side)
                for kind in ("jab", "cross", "hook", "uppercut"):
                    pose = fighter_pose(player=player, now=0, kind=kind, side=side)
                    self.assertEqual(pose.elbows, neutral.elbows)
                    self.assertEqual(pose.hands, neutral.hands)

    def test_shoulders_tilt_with_spine_without_changing_shoulder_width(self):
        for lateral in (-.33, 0, .33):
            pose = fighter_pose(player=True, now=0, lateral=lateral, duck=.36)
            shoulders = sub(pose.shoulders["right"], pose.shoulders["left"])
            self.assertAlmostEqual(dot(shoulders, unit(sub(pose.chest, pose.hip))), 0)
            self.assertAlmostEqual(math.dist(pose.shoulders["right"], pose.shoulders["left"]), .57)

    def test_rear_player_is_larger_and_left_of_opponent(self):
        camera = ArenaCamera((1100, 700))
        player = fighter_pose(player=True, now=0)
        opponent = fighter_pose(player=False, now=0)
        near, far = camera.project(player.head), camera.project(opponent.head)
        self.assertLess(near[0], far[0])
        self.assertLess(near[2], far[2])
        self.assertIsNone(camera.project(camera.eye))

    def test_both_hands_land_on_opponent_instead_of_camera(self):
        for player in (True, False):
            target = fighter_pose(player=not player, now=0).head
            for side in ("left", "right"):
                for kind in ("straight", "hook", "uppercut"):
                    pose = fighter_pose(player=player, now=0, side=side, kind=kind, extension=1)
                    delta = sub(pose.hands[side], target)
                    self.assertLess(math.sqrt(dot(delta, delta)), .24, (player, side, kind))
                    other = "left" if side == "right" else "right"
                    self.assertLess(math.dist(pose.hands[other], pose.head), .40)

    def test_hook_and_uppercut_have_different_midflight_paths(self):
        straight, hook, upper = [fighter_pose(player=True, now=0, side="left", kind=kind, extension=.5)
                                 for kind in ("straight", "hook", "uppercut")]
        self.assertLess(hook.hands["left"][0], straight.hands["left"][0] - .25)
        self.assertLess(upper.hands["left"][1], straight.hands["left"][1] - .3)

    def test_guard_lifts_both_hands_and_duck_moves_head_with_shoulders(self):
        idle = fighter_pose(player=True, now=0, guarding=False)
        guard = fighter_pose(player=True, now=0, guarding=True)
        duck = fighter_pose(player=True, now=0, guarding=True, duck=.4, lateral=-.3)
        for side in ("left", "right"):
            self.assertGreater(guard.hands[side][1], idle.hands[side][1])
            self.assertLess(duck.shoulders[side][1], guard.shoulders[side][1])
        self.assertTrue(.35 < guard.head[1] - duck.head[1] < .48)
        self.assertLess(duck.head[0], guard.head[0])

    def test_arm_lengths_stay_fixed_during_all_six_punches_and_recovery(self):
        for player in (True, False):
            for side in ("left", "right"):
                for kind in ("straight", "hook", "uppercut"):
                    for recovering in (False, True):
                        for step in range(11):
                            pose = fighter_pose(player=player, now=0, side=side, kind=kind,
                                                extension=step / 10, recovering=recovering)
                            for hand in ("left", "right"):
                                self.assertAlmostEqual(math.dist(pose.shoulders[hand], pose.elbows[hand]), UPPER_ARM_LENGTH)
                                self.assertAlmostEqual(math.dist(pose.elbows[hand], pose.hands[hand]), FOREARM_LENGTH)

    def test_unreachable_or_degenerate_arm_targets_do_not_stretch_or_make_nan(self):
        for target, pole in (((50, 30, 40), (0, -1, 0)), ((0, 0, 0), (0, 0, 1)),
                             ((0, 1, 0), (0, 1, 0))):
            elbow, hand = bend_arm((0, 0, 0), target, pole)
            self.assertTrue(all(math.isfinite(v) for point in (elbow, hand) for v in point))
            self.assertAlmostEqual(math.dist((0, 0, 0), elbow), UPPER_ARM_LENGTH)
            self.assertAlmostEqual(math.dist(elbow, hand), FOREARM_LENGTH)

    def test_heavy_punch_turns_shoulders_and_hips_and_pivots_rear_foot(self):
        idle = fighter_pose(player=True, now=0)
        jab = fighter_pose(player=True, now=0, extension=1, side="right")
        cross = fighter_pose(player=True, now=0, extension=1, side="left")
        self.assertGreater(abs(cross.chest_yaw - idle.chest_yaw), abs(jab.chest_yaw - idle.chest_yaw))
        self.assertGreater(abs(cross.chest_yaw - idle.chest_yaw), abs(cross.hip_yaw - idle.hip_yaw))
        self.assertNotEqual(cross.hip_yaw, idle.hip_yaw)
        self.assertGreater(cross.feet["left"][1], cross.feet["right"][1])

    def test_uppercut_loads_low_then_rises_and_recovery_does_not_reload(self):
        loaded = fighter_pose(player=False, now=0, kind="uppercut", preparation=1)
        contact = fighter_pose(player=False, now=0, kind="uppercut", extension=1)
        self.assertGreater(contact.head[1] - loaded.head[1], .15)
        outgoing = fighter_pose(player=True, now=0, kind="hook", extension=.25)
        returning = fighter_pose(player=True, now=0, kind="hook", extension=.25, recovering=True)
        self.assertGreater(returning.chest[1], outgoing.chest[1])

    def test_uppercut_recoil_lifts_chin_and_opposite_hits_recoil_to_opposite_sides(self):
        left = fighter_pose(player=False, now=0, recoil=1, hit_side="left")
        right = fighter_pose(player=False, now=0, recoil=1, hit_side="right")
        upper = fighter_pose(player=False, now=0, recoil=1, hit_kind="uppercut")
        self.assertLess(left.head[0], right.head[0])
        self.assertGreater(upper.head[1], right.head[1])

    def test_opponent_idle_sways_gently_and_keeps_feet_and_guard_close(self):
        poses = [fighter_pose(player=False, now=i / 20) for i in range(200)]
        head_span = max(p.head[0] for p in poses) - min(p.head[0] for p in poses)
        self.assertTrue(.05 < head_span < .16, head_span)
        for pose in poses:
            for side in ("left", "right"):
                self.assertLess(math.dist(pose.hands[side], pose.head), .40)
                self.assertLess(math.dist(pose.feet[side], poses[0].feet[side]), .025)
                self.assertAlmostEqual(math.dist(pose.shoulders[side], pose.elbows[side]), UPPER_ARM_LENGTH)
                self.assertAlmostEqual(math.dist(pose.elbows[side], pose.hands[side]), FOREARM_LENGTH)

    def test_idle_does_not_change_full_impact_or_continue_when_disabled(self):
        for options in ({"extension": 1}, {"preparation": 1}, {"recoil": 1}, {"idle": 0}):
            with self.subTest(options=options):
                self.assertEqual(fighter_pose(player=False, now=0, **options),
                                 fighter_pose(player=False, now=1.3, **options))


class ArenaMotionTests(unittest.TestCase):
    def test_guard_raises_and_lowers_over_multiple_frames(self):
        motion = ArenaMotion()
        motion.update(0, "right", "straight", 0, 0, 0, guarding=True)
        self.assertTrue(0 < motion.guard < 1)
        for frame in range(1, 20):
            motion.update(frame / 60, "right", "straight", 0, 0, 0, guarding=True)
        before = motion.guard
        self.assertGreater(before, .99)
        motion.update(20 / 60, "right", "straight", 0, 0, 0, guarding=False)
        self.assertTrue(0 < motion.guard < before)

    def test_recovery_is_smooth_but_reaches_neutral_and_time_repeat_is_idempotent(self):
        motion = ArenaMotion()
        for frame in range(20):
            motion.update(frame / 60, "left", "hook", 1, -.3, .4)
        before = motion.extension
        motion.update(19 / 60, "left", "hook", 0, 0, 0)
        self.assertEqual(motion.extension, before)
        motion.update(20 / 60, "left", "hook", 0, 0, 0)
        self.assertTrue(0 < motion.extension < before)
        self.assertTrue(motion.recovering)
        for frame in range(21, 80):
            motion.update(frame / 60, "left", "straight", 0, 0, 0)
        self.assertEqual(motion.extension, 0)
        self.assertAlmostEqual(motion.duck, 0, places=6)
        self.assertEqual(motion.kind, "hook")


class ArenaRenderTests(unittest.TestCase):
    def test_player_evasion_pose_ignores_camera_amount_and_early_standing(self):
        with patch.dict(os.environ, {"SDL_VIDEODRIVER": "dummy"}), tempfile.TemporaryDirectory() as directory:
            pygame.display.init()
            pygame.display.set_mode((1100, 700))
            try:
                sequences = []
                for early_standing, offset, vertical in ((False, .27, .13), (True, .85, .70)):
                    scene, animation, defense = ArenaScene(), BoxingAnimation(), DefensePractice()
                    animation.face = OpponentFace(Path(directory) / "missing.png")
                    arms = {side: SimpleNamespace(state="READY", progress=0, kind="straight") for side in ("left", "right")}
                    active = replace(DodgeDetector().snapshot(), state="LEFT", tracked=True,
                                     calibration=1, active=True, offset=offset, vertical=vertical)
                    sequence = []
                    for age in (0, .1, .2, .35, .5, .7):
                        dodge = (replace(active, state="CENTER", active=False, offset=0, vertical=0)
                                 if early_standing and age >= .2 else active)
                        player, _ = scene.draw(pygame.Surface((1100, 700)), animation, 10 + age, arms, dodge,
                                               GuardStatus(10 + age, True), defense)
                        sequence.append(player)
                    sequences.append(sequence)
                self.assertEqual(sequences[0], sequences[1])
            finally:
                pygame.quit()

    def test_compact_camera_without_person_shows_frame_and_keeps_tracking_safe(self):
        import play_sandbag as game
        with patch.dict(os.environ, {"SDL_VIDEODRIVER": "dummy"}):
            pygame.display.init()
            pygame.font.init()
            pygame.display.set_mode((1100, 700))
            try:
                frame = SimpleNamespace(rgb=game.tracking.np.zeros((240, 320, 3), dtype="uint8"),
                                        sequence=1, fps=30, pose=(), hands={}, dodge=None)
                preview = game.CameraPreview()
                preview.draw_compact(pygame.Surface((1100, 700)), frame, True, True, game.base.fonts(), False)
                self.assertEqual(preview.sequence, 1)
                self.assertTrue(preview.mirror)
            finally:
                pygame.quit()

    def test_missing_face_and_active_defenses_render_without_mutating_game_state(self):
        with patch.dict(os.environ, {"SDL_VIDEODRIVER": "dummy"}), tempfile.TemporaryDirectory() as directory:
            pygame.display.init()
            pygame.display.set_mode((1100, 700))
            try:
                scene, animation, defense = ArenaScene(), BoxingAnimation(), DefensePractice()
                animation.face = OpponentFace(Path(directory) / "missing.png")
                arms = {side: SimpleNamespace(state="READY", progress=0, kind="straight") for side in ("left", "right")}
                dodge = DodgeDetector().snapshot()
                before = (defense.hp, defense.phase, defense.blocks, defense.hits)
                for weaving in (False, True):
                    status = replace(dodge, tracked=True, calibration=1, active=True, weaving=weaving,
                                     offset=.3, vertical=.2, weave_origin="left")
                    player, opponent = scene.draw(pygame.Surface((1100, 700)), animation, 10, arms, status,
                                                  GuardStatus(10, True, True, True), defense)
                    self.assertLess(player.head[0], opponent.head[0])
                self.assertEqual((defense.hp, defense.phase, defense.blocks, defense.hits), before)
            finally:
                pygame.quit()


if __name__ == "__main__":
    unittest.main()
