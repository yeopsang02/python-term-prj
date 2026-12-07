import unittest

from defense_practice import DefensePractice, DefenseSample, OPPONENT_ATTACKS, defense_sample
from dodge_detector import DodgeDetector, HeadObservation
from guard_detector import GuardStatus


class OpponentAttackTests(unittest.TestCase):
    def observe(self, game, now, guarding=False, side=None, weave=False):
        game.observe(DefenseSample(now, True, guarding, side is not None, side, weave))
        return game.update(now)

    def windup(self, attack):
        game = DefensePractice((attack,))
        game.start(0)
        self.observe(game, 2)
        return game

    def test_shuffled_groups_include_every_attack_and_stay_fixed_during_windup(self):
        game = DefensePractice()
        game.start(0)
        now = 2
        sequence = []
        for _ in range(20):
            self.observe(game, now)
            attack = game.current_attack
            sequence.append(attack)
            self.observe(game, game.impact_at - .1)
            self.assertEqual(game.current_attack, attack)
            self.observe(game, game.impact_at, guarding=True)
            now = game.result_until + .01
            self.observe(game, now)
            now += .01
            self.observe(game, now)
            now += game.cooldown + .01
        self.assertEqual(tuple(sequence[:2]), OPPONENT_ATTACKS[:2])
        for start in (2, 8, 14):
            self.assertCountEqual(sequence[start:start + 6], OPPONENT_ATTACKS)
            self.assertNotEqual(sequence[start - 1], sequence[start])

    def test_each_hook_and_uppercut_needs_a_weave_in_the_required_direction(self):
        for attack in OPPONENT_ATTACKS[2:]:
            for weave, same_direction, guarding in ((False, True, True), (True, True, False),
                                                    (True, False, True), (False, False, False)):
                with self.subTest(attack=attack, weave=weave, same_direction=same_direction, guarding=guarding):
                    game = self.windup(attack)
                    side = game.required_evade_side if same_direction else ("right" if game.required_evade_side == "left" else "left")
                    result = self.observe(game, game.impact_at, guarding, side, weave)
                    self.assertEqual(result.outcome, "dodged" if weave and same_direction else "hit")
                    self.assertEqual(result.wrong_evasion, not weave)
                    self.assertEqual(result.wrong_direction, not same_direction)
                    self.assertFalse(result.blocked)

    def test_curved_punch_can_be_blocked_with_a_still_guard(self):
        for attack in OPPONENT_ATTACKS[2:]:
            game = self.windup(attack)
            result = self.observe(game, game.impact_at, guarding=True)
            self.assertEqual((result.outcome, result.hp), ("blocked", 100))

    def test_a_weave_started_after_impact_does_not_save_a_side_dodge(self):
        game = self.windup(OPPONENT_ATTACKS[2])
        impact, side = game.impact_at, game.required_evade_side
        self.observe(game, impact - .02, side=side)
        result = self.observe(game, impact + .02, side=side, weave=True)
        self.assertEqual((result.outcome, result.wrong_evasion), ("hit", True))

    def test_weaving_from_a_duck_evades_a_hook_and_uppercut_at_center(self):
        for attack in (OPPONENT_ATTACKS[2], OPPONENT_ATTACKS[5]):
            detector = DodgeDetector()
            game = DefensePractice((attack,))
            game.start(1)
            destination = game.required_evade_side
            origin_sign = 1 if destination == "right" else -1
            impact = 1 + game.cooldown + game.weave_windup
            results = []
            for index in range(96):
                now = index / 20
                x, y = 0, 0
                if impact - .75 <= now < impact - .35:
                    x = origin_sign * .34
                    y = .22
                elif now >= impact - .35:
                    y = .22
                detector.update(now, HeadObservation(320 + x * 200, 200, y=200 + y * 200))
                game.observe(defense_sample(GuardStatus(now, True), detector.snapshot()))
                result = game.update(now)
                if result:
                    results.append((result.outcome, result.weaving, result.evade_side))
            self.assertEqual(results, [("dodged", True, destination)])
