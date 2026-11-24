"""플레이어 화면 기준 방향과 회피 중 가드 무효를 공격 도착 시점에 검사한다."""

import unittest

from defense_practice import DefensePractice, DefenseSample, defense_sample
from dodge_detector import DodgeDetector, DodgeStatus, HeadObservation
from guard_detector import GuardStatus


class DirectionalDefenseTests(unittest.TestCase):
    def at(self, game, now, side=None, guard=False, evading=None):
        game.observe(DefenseSample(now, True, guard, side is not None if evading is None else evading, side))
        return game.update(now)

    def windup(self, second=False):
        game = DefensePractice()
        game.start(0)
        self.at(game, 0)
        self.at(game, 2)
        if second:
            self.at(game, 3, guard=True)
            self.at(game, 3.81)
            self.at(game, 3.82)
            self.at(game, 5.83)
        return game

    def test_required_direction_matches_opponent_glove_on_player_screen(self):
        jab = self.windup()
        cross = self.windup(True)
        self.assertEqual((jab.attack_kind, jab.attack_side, jab.required_evade_side), ("jab", "left", "right"))
        self.assertEqual((cross.attack_kind, cross.attack_side, cross.required_evade_side), ("cross", "right", "left"))

    def test_both_gloves_and_both_directions_ignore_guard_during_evasion(self):
        for second in (False, True):
            for side in ("left", "right"):
                for guard in (False, True):
                    with self.subTest(second=second, side=side, guard=guard):
                        game = self.windup(second)
                        result = self.at(game, game.impact_at, side, guard)
                        correct = side == game.required_evade_side
                        self.assertEqual(result.outcome, "dodged" if correct else "hit")
                        self.assertEqual(result.damage, 0 if correct else 10)
                        self.assertFalse(result.blocked)
                        self.assertEqual(result.wrong_direction, not correct)
                        self.assertEqual((result.evade_side, result.required_side), (side, game.required_evade_side))

    def test_guard_still_blocks_without_evasion(self):
        for second in (False, True):
            game = self.windup(second)
            result = self.at(game, game.impact_at, guard=True)
            self.assertEqual(result.outcome, "blocked")
            self.assertFalse(result.wrong_direction)

    def test_unknown_evasion_direction_cannot_fall_back_to_guard(self):
        game = self.windup()
        result = self.at(game, game.impact_at, guard=True, evading=True)
        self.assertEqual((result.outcome, result.hp), ("hit", 90))

    def test_late_correct_direction_cannot_undo_wrong_direction_hit(self):
        game = self.windup()
        self.at(game, 2.95, "left", True)
        result = self.at(game, 3.05, "right", True)
        self.assertEqual((result.outcome, result.evade_side), ("hit", "left"))

    def test_late_wrong_direction_cannot_undo_timely_correct_dodge(self):
        game = self.windup()
        self.at(game, 2.95, "right", True)
        result = self.at(game, 3.05, "left", True)
        self.assertEqual((result.outcome, result.evade_side), ("dodged", "right"))

    def test_center_weave_uses_destination_even_with_both_hands_guarding(self):
        for origin, destination in (("left", "right"), ("right", "left")):
            game = self.windup()
            dodge = DodgeStatus("CENTER", 0, 1, {}, True, .22, True,
                                weaving=True, weave_origin=origin)
            sample = defense_sample(GuardStatus(3, True, True, True), dodge)
            self.assertEqual(sample.evade_side, destination)
            game.observe(sample)
            result = game.update(3)
            self.assertEqual(result.outcome, "dodged" if destination == "right" else "hit")
            self.assertFalse(result.blocked)

    def test_real_weave_paths_apply_direction_at_center_impact(self):
        for sign in (1, -1):
            for guard in (False, True):
                with self.subTest(sign=sign, guard=guard):
                    detector, game, results = DodgeDetector(), DefensePractice(), []
                    for index in range(91):
                        now = index * .05
                        x, y = 0, 0
                        if 3.25 <= now < 3.65:
                            x, y = sign * .34, .22 if now >= 3.5 else 0
                        elif 3.65 <= now:
                            x, y = 0, .22
                        detector.update(now, HeadObservation(320 + x * 200, 200, y=200 + y * 200))
                        game.observe(defense_sample(GuardStatus(now, True, guard, guard), detector.snapshot()))
                        if index == 20:
                            game.start(now)
                        result = game.update(now)
                        if result:
                            self.assertEqual(detector.state, "CENTER")
                            results.append(result.outcome)
                    self.assertEqual(results, ["dodged" if sign == 1 else "hit"])
                    self.assertEqual(game.blocks, 0)

    def test_wrong_direction_damage_is_counted_once_per_attack(self):
        game = self.windup()
        self.at(game, 3, "left", True)
        for i in range(1, 20):
            self.at(game, 3 + i * .02, "left", True)
        self.assertEqual((game.hp, game.hits, game.blocks), (90, 1, 0))


if __name__ == "__main__":
    unittest.main()
