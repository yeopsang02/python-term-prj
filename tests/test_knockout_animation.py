"""상대 KO 접촉·쓰러짐·별과 결과 화면 지연을 검사한다."""

import math
import os
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import pygame

from arena_scene import ArenaScene, falling_fighter_pose, fighter_pose
from boxing_scene import BoxingAnimation, draw_opponent, AttackPose
from defense_practice import DefensePractice
from guard_detector import GuardStatus
from knockout_animation import KO_FALL_SECONDS, KO_RESULT_DELAY, KnockoutAnimation
from match_round import MatchRound
import play_sandbag as game
from punch_detector import PunchEvent
from sandbag_session import KeyboardInput, SandbagSession


class KnockoutTests(unittest.TestCase):
    def test_fall_ends_once_and_stars_continue_without_standing_back_up(self):
        ko = KnockoutAnimation()
        self.assertTrue(ko.result_ready(0))
        ko.start(10)
        ko.start(11)
        self.assertEqual(ko.started_at, 10)
        self.assertFalse(ko.active(9.9))
        self.assertEqual(ko.sample(10).fall, 0)
        self.assertTrue(0 < ko.sample(10 + KO_FALL_SECONDS / 2).fall < 1)
        for age in (KO_FALL_SECONDS, KO_RESULT_DELAY, 10):
            self.assertEqual((ko.sample(10 + age).fall, ko.sample(10 + age).stars), (1, 1))
        self.assertFalse(ko.result_ready(10 + KO_RESULT_DELAY - .001))
        self.assertTrue(ko.result_ready(10 + KO_RESULT_DELAY))

    def test_fall_waits_for_the_finishing_punch_contact(self):
        animation = BoxingAnimation()
        animation.hit("left", 10, "hook")
        contact = animation.pending_impacts[-1][0]
        animation.start_knockout(10)
        self.assertEqual(animation.knockout.started_at, contact)
        self.assertFalse(animation.knockout.active(contact - .001))
        self.assertTrue(animation.knockout.active(contact))

    def test_result_gate_waits_for_opponent_fall_and_reset_clears_it(self):
        match, animation = MatchRound(), BoxingAnimation()
        match.start(0)
        match.update(10, 100, 0)
        animation.start_knockout(10)
        self.assertFalse(game.match_result_visible(match, animation, 10.5))
        self.assertTrue(game.match_result_visible(match, animation, 10 + KO_RESULT_DELAY))
        fresh = BoxingAnimation()
        self.assertIsNone(fresh.knockout.started_at)
        self.assertIsNone(fresh.ko_sprite)

    def test_player_ko_or_time_decision_does_not_wait_for_opponent_fall(self):
        for now, player_hp, opponent_hp in ((10, 0, 100), (90, 100, 50)):
            match, animation = MatchRound(), BoxingAnimation()
            match.start(0)
            match.update(now, player_hp, opponent_hp)
            self.assertTrue(game.match_result_visible(match, animation, now))
            self.assertIsNone(animation.knockout.started_at)

    def test_falling_pose_preserves_bones_and_lands_above_the_mat(self):
        standing = fighter_pose(player=False, now=10)
        self.assertEqual(falling_fighter_pose(standing, 0), standing)
        for progress in (.1, .4, .7, 1.):
            fallen = falling_fighter_pose(standing, progress)
            self.assertAlmostEqual(math.dist(fallen.hip, fallen.chest), math.dist(standing.hip, standing.chest))
            for side in ("left", "right"):
                for first, second in (("shoulders", "elbows"), ("elbows", "hands"), ("knees", "ankles")):
                    self.assertAlmostEqual(math.dist(getattr(fallen, first)[side], getattr(fallen, second)[side]),
                                           math.dist(getattr(standing, first)[side], getattr(standing, second)[side]))
                self.assertGreaterEqual(fallen.feet[side][1], .069)
        self.assertLess(fallen.head[1], standing.head[1] * .4)

    def test_real_game_starts_opponent_knockout_and_keeps_result_hidden(self):
        args = SimpleNamespace(camera=0, backend="auto", fist_threshold=.5, diagnostics=False,
                               self_test=False, demo=True, no_mirror=False, mute=True, duration=None)
        now = time.perf_counter()
        keyboard, session, animation, match = KeyboardInput(now), SandbagSession(), BoxingAnimation(), MatchRound()
        session.opponent_hp = 5
        session.groggy.used = True  # 한 번 부활한 뒤 두 번째 다운은 최종 KO다.
        match.start(now - 1)
        keyboard.update = Mock(return_value=[PunchEvent("left", "extended", now, 1)])
        with (patch.dict(os.environ, {"SDL_VIDEODRIVER": "dummy"}),
              patch.object(game, "KeyboardInput", return_value=keyboard),
              patch.object(game, "SandbagSession", return_value=session),
              patch.object(game, "BoxingAnimation", return_value=animation),
              patch.object(game, "MatchRound", return_value=match),
              patch.object(game, "BackgroundMusic"), patch.object(game, "render"),
              patch.object(game, "draw_match_result") as result_screen,
              patch.object(pygame.event, "get", return_value=[pygame.event.Event(pygame.QUIT)]),
              patch("builtins.print")):
            self.assertEqual(game.run(args), 0)
        self.assertEqual((session.opponent_hp, match.result.reason), (0, "ko"))
        self.assertIsNotNone(animation.knockout.started_at)
        result_screen.assert_not_called()


class KnockoutRenderTests(unittest.TestCase):
    def test_both_views_show_fall_and_orbiting_stars_without_changing_hp(self):
        with patch.dict(os.environ, {"SDL_VIDEODRIVER": "dummy"}):
            pygame.display.init()
            pygame.display.set_mode((1100, 700))
            try:
                keyboard, animation, defense = KeyboardInput(0), BoxingAnimation(), DefensePractice()
                scene = ArenaScene()
                arms = keyboard.detector.snapshot()
                dodge = keyboard.dodge_detector.snapshot()
                animation.start_knockout(10)
                surface = pygame.Surface((1100, 700), pygame.SRCALPHA)
                frames = []
                for age in (0, .4, .8, 1.2, 1.5, 2.):
                    scene.draw(surface, animation, 10 + age, arms, dodge, GuardStatus(10 + age, True), defense)
                    surface.fill((0, 0, 0, 0))
                    draw_opponent(surface, animation, AttackPose("left", "jab"), 10 + age, 0)
                    if age in (1.5, 2.):
                        frames.append(pygame.image.tobytes(surface, "RGBA"))
                self.assertNotEqual(frames[0], frames[1])
                self.assertEqual(defense.hp, 100)
                self.assertIsNotNone(animation.ko_sprite)
                self.assertLess(scene.ko_initial_pose.head[1] - scene.ko_initial_pose.hip[1], 1.5)
            finally:
                pygame.quit()


if __name__ == "__main__":
    unittest.main()
