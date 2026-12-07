"""필살기 컷인·느린 접촉·타격 정지·일반 펀치 복구를 확인한다."""

from contextlib import redirect_stdout
import io
import os
import unittest
from unittest.mock import patch

import pygame

from boxing_scene import BoxingAnimation
from game_audio import make_special_sounds
from match_round import MatchRound
import play_sandbag as game
from punch_animation import PresetPunch, PUNCH_TIMINGS
from sandbag_session import SandbagSession
from special_effects import draw_special_background, draw_special_contact
from special_move import SPECIAL_INTRO_SECONDS, SPECIAL_TIMINGS


class CinematicTimingTests(unittest.TestCase):
    def test_intro_precedes_punch_and_contact_damage_sound_and_hitstop_agree(self):
        session, animation, match = SandbagSession(), BoxingAnimation(), MatchRound()
        session.special.charge = 4
        match.start(0)

        def tick(now):
            with redirect_stdout(io.StringIO()):
                game.update_special_move(session, animation, match, now, 100, now, True)
            return animation.update(1 / 60, now)

        tick(10)
        tick(10.3)
        tick(10.3 + SPECIAL_INTRO_SECONDS - .01)
        self.assertEqual(session.opponent_hp, 100)
        self.assertIsNone(animation.punches["left"].started_at)
        launch = 10.3 + SPECIAL_INTRO_SECONDS + .01
        tick(launch)
        timing = SPECIAL_TIMINGS["uppercut"]
        contact = launch + timing.load + timing.strike
        self.assertEqual(tick(contact - .01), [])
        self.assertEqual(session.opponent_hp, 100)
        self.assertEqual(tick(contact), ["left"])
        self.assertEqual(session.opponent_hp, 90)
        self.assertEqual(animation.special_impact_at, contact)
        for age in (.01, .06, .10):
            self.assertAlmostEqual(animation.punches["left"].sample(contact + age).extension, 1.)
            self.assertEqual(animation.opponent_recoil(contact + age), 1.)
        self.assertTrue(any(animation.attack_shake(contact + .02)))
        self.assertEqual(animation.attack_shake(contact + 1), (0, 0))
        self.assertEqual(tick(contact + .01), [])
        self.assertEqual(session.opponent_hp, 90)

    def test_slow_clip_does_not_change_the_next_normal_punch(self):
        punch = PresetPunch("left")
        punch.start(10, "uppercut", timing=SPECIAL_TIMINGS["uppercut"])
        self.assertTrue(punch.sample(10.4).active)
        self.assertLess(punch.sample(10.4).extension, 1)
        punch.start(12, "straight")
        self.assertEqual(punch.timing, PUNCH_TIMINGS["cross"])
        self.assertFalse(punch.sample(12.5).active)

    def test_final_hit_shakes_harder_and_recoil_fades_after_hold(self):
        first, final = BoxingAnimation(), BoxingAnimation()
        for animation, step in ((first, 0), (final, 2)):
            animation.start_special(9)
            animation.special_step = step
            animation.show_impact("left", 10, "straight", False)
        self.assertGreater(abs(final.attack_shake(10)[0]), abs(first.attack_shake(10)[0]))
        self.assertEqual(final.opponent_recoil(10.19), 1)
        self.assertLess(first.opponent_recoil(10.19), 1)
        self.assertEqual(final.opponent_recoil(11), 0)

    def test_deadline_cancels_an_overdue_visual_contact_without_damage_or_sound(self):
        session, animation, match = SandbagSession(), BoxingAnimation(), MatchRound()
        session.special.charge = 4
        match.start(0)
        with redirect_stdout(io.StringIO()):
            for now in (10, 10.3, 10.3 + SPECIAL_INTRO_SECONDS + .01):
                game.update_special_move(session, animation, match, now, 100, now, True)
            self.assertTrue(animation.pending_impacts)
            game.update_special_move(session, animation, match, match.deadline, 100, match.deadline, False)
        self.assertFalse(session.special.active)
        self.assertEqual(animation.update(.1, match.deadline), [])
        self.assertIsNone(animation.special_impact_at)
        self.assertEqual(session.opponent_hp, 100)


class CinematicRenderTests(unittest.TestCase):
    def test_both_views_render_intro_slow_strike_and_contact_without_changing_input_panel(self):
        with patch.dict(os.environ, {"SDL_VIDEODRIVER": "dummy"}):
            pygame.display.init()
            pygame.font.init()
            pygame.display.set_mode(game.CANVAS_SIZE)
            try:
                screen = pygame.Surface(game.CANVAS_SIZE)
                fonts = game.base.fonts() + [pygame.font.Font("C:/Windows/Fonts/malgun.ttf", 48)
                                             if os.path.exists("C:/Windows/Fonts/malgun.ttf") else pygame.font.Font(None, 48)]
                keyboard, session, match = game.KeyboardInput(0), SandbagSession(), MatchRound()
                match.start(0)
                for detail in (False, True):
                    animation = BoxingAnimation()
                    animation.start_special(10)
                    animation.scripted_punches = True
                    for now in (10.3, 11.2, 11.8):
                        if now == 11.2:
                            animation.hit("left", now, "uppercut", timing=SPECIAL_TIMINGS["uppercut"])
                        animation.update(1 / 60, now)
                        game.render(screen, session, animation, now, fonts, keyboard.detector.snapshot(),
                                    game.CameraPreview(), None, True, True, True, "", keyboard.dodge_detector.snapshot(),
                                    game.GuardStatus(now, True), game.DefensePractice(), match, True,
                                    game.OpponentEvasion(), arena=game.ArenaScene(), detail_view=detail)
                        self.assertEqual(session.opponent_hp, 100)
                        self.assertEqual(screen.get_at((1110, 500))[:3], game.BG)
            finally:
                pygame.quit()

    def test_effects_stay_inside_the_fight_viewport(self):
        animation = BoxingAnimation()
        screen = pygame.Surface((400, 300))
        screen.fill((123, 123, 123))
        animation.start_special(10)
        rect = pygame.Rect(50, 50, 300, 200)
        draw_special_background(screen, animation, 10.3, rect, (200, 140))
        animation.show_impact("left", 10.3, "uppercut", False)
        draw_special_contact(screen, animation, 10.35, rect, (200, 140))
        self.assertEqual(screen.get_at((20, 20))[:3], (123, 123, 123))
        self.assertNotEqual(screen.get_at((70, 70))[:3], (123, 123, 123))

    def test_muted_special_sounds_do_not_initialize_audio(self):
        self.assertEqual(make_special_sounds(disabled=True), (None, None))


if __name__ == "__main__":
    unittest.main()
