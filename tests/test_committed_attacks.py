"""회피·추적 누락이 시작한 상대 공격을 지우거나 내 회피를 늦추지 않는다."""

import unittest

from boxing_scene import BoxingAnimation, EVASION_SLOW_SECONDS, opponent_pose
from defense_practice import DefensePractice, DefenseSample, OPPONENT_ATTACKS
from dodge_detector import DodgeStatus
from evasion_animation import WEAVE_SECONDS
from sandbag_session import SandbagSession


class CommittedAttackTests(unittest.TestCase):
    def attack(self, attack):
        game = DefensePractice((attack,))
        game.start(0)
        game.observe(DefenseSample(2, True, False))
        game.update(2)
        return game

    def test_short_tracking_gap_then_correct_evasion_keeps_the_same_attack_and_impact(self):
        for attack in OPPONENT_ATTACKS:
            with self.subTest(attack=attack):
                game = self.attack(attack)
                impact = game.impact_at
                game.observe(DefenseSample(impact - .16, False, False))
                game.update(impact - .16)
                self.assertEqual((game.phase, game.impact_at, game.attack), ("WINDUP", impact, 1))
                game.observe(DefenseSample(impact, True, False, True, game.required_evade_side, game.needs_weave))
                result = game.update(impact)
                self.assertEqual((result.outcome, result.damage), ("dodged", 0))
                self.assertEqual(opponent_pose(game, impact).extension, 1)
                self.assertEqual(opponent_pose(game, impact + .4).extension, 1)
                self.assertEqual((game.evades, game.hits, game.attack), (1, 0, 1))

    def test_missing_tracking_at_impact_finishes_punch_without_awarding_a_dodge_or_damage(self):
        for attack in OPPONENT_ATTACKS:
            game = self.attack(attack)
            impact = game.impact_at
            game.observe(DefenseSample(impact, False, False))
            result = game.update(impact)
            self.assertTrue(result.untracked)
            self.assertEqual(opponent_pose(game, impact).extension, 1)
            self.assertGreater(opponent_pose(game, impact + .05).extension, 0)
            self.assertEqual(opponent_pose(game, impact + .4).extension, 0)
            session = SandbagSession()
            session.record_defense(result)
            self.assertEqual((game.hp, game.evades, game.blocks, game.hits, session.special.charge), (100, 0, 0, 0, 0))

    def test_continuing_tracking_loss_does_not_restart_or_disappear_mid_punch(self):
        game = self.attack(OPPONENT_ATTACKS[2])
        impact = game.impact_at
        for now in (2.1, 2.5, 3, impact - .01):
            game.observe(DefenseSample(now, False, False))
            game.update(now)
            self.assertEqual((game.phase, game.attack, game.impact_at), ("WINDUP", 1, impact))
        game.observe(DefenseSample(impact, False, False))
        game.update(impact)
        until = game.result_until
        game.observe(DefenseSample(impact + .1, False, False))
        game.update(impact + .1)
        self.assertEqual(game.result_until, until)
        self.assertGreater(opponent_pose(game, impact + .1).extension, 0)
        game.update(until + .01)
        self.assertEqual((game.phase, game.attack), ("WAIT", 1))
        game.update(until + 10)
        self.assertIsNone(game.next_at)

    def test_player_weave_speed_is_independent_of_success_and_opponent_slow_motion(self):
        game = self.attack(OPPONENT_ATTACKS[2])
        impact = game.impact_at
        side = game.required_evade_side
        status = DodgeStatus("CENTER", 0, 1, {}, True, active=True, weaving=True,
                             weave_origin="left" if side == "right" else "right")
        normal, successful = BoxingAnimation(), BoxingAnimation()
        normal.evasion_pose(status, impact)
        successful.evasion_pose(status, impact)
        game.observe(DefenseSample(impact, True, False, True, side, True))
        self.assertTrue(game.update(impact).evaded)
        successful.receive_evasion(impact, side, True)
        for index in range(1, 61):
            now = impact + index / 60
            self.assertEqual(normal.evasion_pose(status, now), successful.evasion_pose(status, now))
        self.assertFalse(successful.evasion.sample(impact + WEAVE_SECONDS + .01).active)
        self.assertEqual(opponent_pose(game, impact + EVASION_SLOW_SECONDS - .01).extension, 1)


if __name__ == "__main__":
    unittest.main()
