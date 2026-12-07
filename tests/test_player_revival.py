"""실제 손목·손가락 경로의 합장 비비기와 플레이어 HP 20 부활을 확인한다."""

from contextlib import redirect_stdout
from collections import defaultdict
import io
import math
import os
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import play_sandbag as game

from boxing_scene import BoxingAnimation
from defense_practice import DefensePractice
from match_round import MatchRound
from opponent_evasion import OpponentEvasion
from player_revival import PlayerRevival, PrayerObservation, prayer_observation
from play_sandbag import update_match_flow
from punch_delivery import PunchDelivery, dispatch_punch
from punch_detector import PunchEvent
from sandbag_session import SandbagSession


def prayer_pose(at=0., *, rub=False, translate=0.):
    point = lambda x=.5, y=.4: SimpleNamespace(x=x, y=y, z=0., visibility=.99, presence=.99)
    pose = [point() for _ in range(33)]
    pose[11], pose[12] = point(.65, .4), point(.35, .4)
    delta = .025 * math.sin(at * math.tau * 2.5) if rub else 0.
    for x, direction, wrist, fingers in ((.49, 1, 15, (17, 19)), (.51, -1, 16, (18, 20))):
        pose[wrist] = point(x, .55 + direction * delta)
        for index in fingers:
            pose[index] = point(x, .43 + direction * delta)
    for landmark in pose:
        landmark.y += translate
    return pose


class RubDetectionTests(unittest.TestCase):
    def test_pose_fallback_recognizes_overlapping_palms_without_hand_model(self):
        observation = prayer_observation(prayer_pose(), {}, 640, 480)
        self.assertIsNotNone(observation)
        self.assertLess(math.dist(observation.left, observation.right), .4)

    def test_separated_hands_missing_tracking_and_downward_fingers_are_rejected(self):
        for kind in ("separated", "missing", "downward"):
            pose = prayer_pose()
            if kind == "separated":
                for index in (15, 17, 19):
                    pose[index].x = .75
            elif kind == "missing":
                pose[15].visibility = .1
            else:
                for index in (17, 18, 19, 20):
                    pose[index].y = .7
            self.assertIsNone(prayer_observation(pose, {}, 640, 480))

    def test_static_prayer_common_body_motion_and_tiny_jitter_cannot_revive(self):
        for kind in ("static", "body_motion", "jitter"):
            revival = PlayerRevival()
            revival.begin(0)
            for index in range(161):
                now = index / 20
                shift = .03 * math.sin(now * 4) if kind == "body_motion" else 0.
                observation = prayer_observation(prayer_pose(translate=shift), {}, 640, 480)
                if kind == "jitter":
                    observation = PrayerObservation((0, .003 * math.sin(now * 19)), (0, 0))
                self.assertFalse(revival.observe(now, observation))
            self.assertEqual(revival.progress, 0)

    def test_real_rubbing_trajectory_needs_five_seconds_of_motion(self):
        revival = PlayerRevival()
        revival.begin(0)
        completed = None
        for index in range(141):
            now = index / 20
            observation = prayer_observation(prayer_pose(now, rub=True), {}, 640, 480)
            if revival.observe(now, observation):
                completed = now
                break
        self.assertIsNotNone(completed)
        self.assertGreaterEqual(completed, 5)
        self.assertLess(completed, 6.5)

    def test_duplicate_frame_gap_and_stopped_rubbing_do_not_add_time(self):
        revival = PlayerRevival()
        revival.begin(10)
        for _ in range(200):
            self.assertFalse(revival.observe(10, demo_rubbing=True))
        self.assertEqual(revival.progress, 0)
        for index in range(1, 41):
            revival.observe(10 + index / 20, demo_rubbing=True)
        self.assertAlmostEqual(revival.progress, 2)
        revival.observe(12.1, demo_rubbing=False)
        revival.observe(12.5, demo_rubbing=False)
        self.assertEqual(revival.progress, 0)
        revival.observe(16, demo_rubbing=True)
        self.assertEqual(revival.progress, 0)

    def test_down_count_uses_wall_time_independently_of_rubbing_progress(self):
        revival = PlayerRevival()
        revival.begin(10)
        for elapsed, expected in ((0, 10), (.999, 10), (1, 9), (5, 5), (9.999, 1), (10, 0), (12, 0)):
            self.assertEqual(revival.countdown(10 + elapsed), expected)
        for index in range(41):
            revival.observe(10 + index / 20, demo_rubbing=True)
        self.assertAlmostEqual(revival.progress, 2)
        revival.observe(12.4, demo_rubbing=False)
        self.assertEqual(revival.progress, 0)
        self.assertEqual(revival.countdown(12.4), 8)

    def test_rubbing_samples_at_or_after_deadline_cannot_complete_revival(self):
        revival = PlayerRevival()
        revival.begin(0)
        for index in range(100):
            self.assertFalse(revival.observe(5 + index / 20, demo_rubbing=True))
        self.assertFalse(revival.observe(10, demo_rubbing=True))
        self.assertFalse(revival.observe(10.05, demo_rubbing=True))
        self.assertLess(revival.progress, 5)


class PlayerRevivalFlowTests(unittest.TestCase):
    def setUp(self):
        self.session, self.animation, self.defense = SandbagSession(), BoxingAnimation(), DefensePractice()
        self.match, self.opponent = MatchRound(), OpponentEvasion()
        self.match.start(0)
        self.defense.start(0)
        self.defense.hp = 0

    def tick(self, now, *, rubbing=None, observation=None):
        with redirect_stdout(io.StringIO()):
            return update_match_flow(self.session, self.animation, self.defense, self.match, self.opponent, now,
                                     captured_at=now, prayer=observation, demo_rubbing=rubbing)

    def revive(self):
        self.tick(10)
        for index in range(1, 103):
            now = 10 + index / 20
            self.tick(now, rubbing=True)
            if self.match.running:
                return now
        self.fail("player did not revive after five seconds")

    def test_first_player_death_waits_for_gesture_with_clock_and_opponent_stopped(self):
        self.assertIsNone(self.tick(10))
        self.assertIsNone(self.tick(19.999))
        self.assertTrue(self.session.player_revival.active)
        self.assertTrue(self.animation.player_downed)
        self.assertTrue(self.match.paused)
        self.assertEqual(self.match.remaining(20), 80)
        self.assertIsNone(self.match.result)
        self.assertFalse(self.defense.armed)

    def test_ten_second_count_ends_in_ko_without_camera_samples(self):
        self.tick(10)
        with redirect_stdout(io.StringIO()):
            result = update_match_flow(self.session, self.animation, self.defense, self.match, self.opponent, 20)
        self.assertEqual((result.outcome, result.reason, result.elapsed), ("lost", "ko", 10))
        self.assertFalse(self.session.player_revival.active)
        self.assertIsNone(self.session.player_revival.resumed_at)
        self.assertFalse(self.match.running)
        self.assertFalse(self.match.paused)
        self.assertEqual(self.match.remaining(50), 80)
        self.assertEqual(self.defense.hp, 0)
        self.assertTrue(self.animation.player_downed)
        self.assertIsNone(self.tick(21, rubbing=True))

    def test_rubbing_started_too_late_loses_at_deadline(self):
        self.tick(10)
        for index in range(100):
            self.assertIsNone(self.tick(15 + index / 20, rubbing=True))
        self.assertAlmostEqual(self.session.player_revival.progress, 4.95)
        result = self.tick(20, rubbing=True)
        self.assertEqual((result.outcome, result.reason), ("lost", "ko"))
        self.assertEqual(self.defense.hp, 0)

    def test_rubbing_can_complete_just_before_deadline(self):
        self.tick(10)
        for index in range(101):
            self.tick(14.99 + index / 20, rubbing=True)
        self.assertEqual(self.defense.hp, 20)
        self.assertTrue(self.match.running)
        self.assertIsNone(self.tick(20))
        self.assertIsNone(self.match.result)

    def test_delayed_success_sample_cannot_revive_after_wall_clock_expiry(self):
        self.tick(10)
        for index in range(100):
            self.tick(14.99 + index / 20, rubbing=True)
        with redirect_stdout(io.StringIO()):
            result = update_match_flow(self.session, self.animation, self.defense, self.match, self.opponent,
                                       20.1, captured_at=19.99, demo_rubbing=True)
        self.assertEqual(result.outcome, "lost")
        self.assertEqual(self.defense.hp, 0)

    def test_five_second_rub_revives_at_twenty_hp_and_restarts_defense_from_wait(self):
        resume = self.revive()
        self.assertEqual((self.defense.hp, self.session.opponent_hp), (20, 100))
        self.assertTrue(self.match.running)
        self.assertAlmostEqual(self.match.remaining(resume), 80)
        self.assertFalse(self.animation.player_downed)
        self.assertEqual((self.defense.phase, self.defense.armed), ("WAIT", True))
        self.assertEqual(self.defense.next_at, resume + self.defense.cooldown)
        self.assertTrue(self.session.player_revival.fight_visible(resume))

    def test_camera_geometry_path_reaches_live_match_revival(self):
        self.tick(10)
        for index in range(1, 141):
            now = 10 + index / 20
            observation = prayer_observation(prayer_pose(now, rub=True), {}, 640, 480)
            self.tick(now, observation=observation)
            if self.match.running:
                break
        self.assertEqual(self.defense.hp, 20)
        self.assertIsNotNone(self.session.player_revival.resumed_at)

    def test_second_player_death_is_final_ko_and_timeout_never_revives(self):
        resume = self.revive()
        self.defense.hp = 0
        result = self.tick(resume + 1)
        self.assertEqual((result.outcome, result.reason), ("lost", "ko"))
        self.setUp()
        self.defense.hp = 50
        result = self.tick(90)
        self.assertEqual(result.reason, "time")
        self.assertFalse(self.session.player_revival.used)
        self.defense.hp = 0
        self.assertIsNone(self.tick(91))
        self.assertFalse(self.session.player_revival.used)
        self.setUp()
        self.assertIsNotNone(self.tick(90))
        self.assertFalse(self.session.player_revival.used)

    def test_revival_does_not_consume_opponent_revival_and_discards_delayed_punches(self):
        resume = self.revive()
        event = PunchEvent("left", "extended", 12, 1)
        self.assertFalse(dispatch_punch(self.session, PunchDelivery(event, resume), resume, 0, 20).hit)
        self.assertFalse(self.session.groggy.used)
        self.session.opponent_hp = 0
        self.assertIsNone(self.tick(resume + .5))
        self.assertTrue(self.session.groggy.active)
        self.assertTrue(self.session.player_revival.used)

    def test_full_reset_restores_the_players_revival_chance(self):
        self.revive()
        fresh = SandbagSession()
        self.assertFalse(fresh.player_revival.used)
        self.assertFalse(fresh.player_revival.active)
        self.assertEqual(fresh.player_revival.progress, 0)
        fresh.player_revival.begin(100)
        self.assertEqual(fresh.player_revival.countdown(100), 10)

    def test_real_keyboard_game_loop_revives_with_v_without_showing_a_loss(self):
        args = SimpleNamespace(camera=0, backend="auto", fist_threshold=.5, diagnostics=False,
                               self_test=False, demo=True, no_mirror=False, mute=True, duration=None)
        keyboard = game.KeyboardInput(100)
        keyboard.update = Mock(return_value=[])
        self.match = MatchRound()
        self.match.start(100)
        frame = 0

        def events():
            nonlocal frame
            frame += 1
            return [game.pygame.event.Event(game.pygame.QUIT)] if self.defense.hp > 0 or frame > 150 else []

        with (patch.dict(os.environ, {"SDL_VIDEODRIVER": "dummy"}),
              patch.object(game, "KeyboardInput", return_value=keyboard),
              patch.object(game, "SandbagSession", return_value=self.session),
              patch.object(game, "BoxingAnimation", return_value=self.animation),
              patch.object(game, "MatchRound", return_value=self.match),
              patch.object(game, "DefensePractice", return_value=self.defense),
              patch.object(game, "BackgroundMusic"), patch.object(game, "render"),
              patch.object(game.GameDisplay, "present"),
              patch.object(game, "draw_match_result") as result_screen,
              patch.object(game.pygame.time, "Clock") as clock,
              patch.object(game.time, "perf_counter", side_effect=[100 + i / 20 for i in range(200)]),
              patch.object(game.pygame.event, "get", side_effect=events),
              patch.object(game.pygame.key, "get_pressed", return_value=defaultdict(bool, {game.pygame.K_v: True})),
              patch("builtins.print")):
            clock.return_value.tick.return_value = 50
            self.assertEqual(game.run(args), 0)
        self.assertEqual(self.defense.hp, 20)
        self.assertTrue(self.match.running)
        self.assertAlmostEqual(self.match.remaining(self.session.player_revival.resumed_at), 89.95)
        result_screen.assert_not_called()


if __name__ == "__main__":
    unittest.main()
