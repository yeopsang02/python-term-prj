import unittest

from match_round import MatchRound


class MatchRoundTests(unittest.TestCase):
    def test_timer_starts_at_ninety_and_expires_at_the_exact_boundary(self):
        match = MatchRound()
        self.assertEqual(match.remaining(100), 90)
        self.assertIsNone(match.update(100, 100, 100))
        match.start(100)
        match.start(120)
        self.assertEqual(match.remaining(120), 70)
        self.assertIsNone(match.update(189.999, 100, 100))
        self.assertEqual(match.update(190, 100, 100).outcome, "draw")
        self.assertEqual(match.remaining(200), 0)

    def test_time_result_uses_only_remaining_health(self):
        for own, opponent, outcome in ((80, 75, "won"), (70, 75, "lost"), (80, 80, "draw")):
            with self.subTest(outcome=outcome):
                match = MatchRound()
                match.start(1)
                result = match.update(91, own, opponent)
                self.assertEqual((result.outcome, result.reason, result.elapsed), (outcome, "time", 90))
                self.assertIsNone(match.update(92, 1, 1))
                self.assertEqual((match.result.player_hp, match.result.opponent_hp), (own, opponent))

    def test_knockout_ends_the_round_early_and_freezes_the_clock(self):
        for own, opponent, outcome in ((90, 0, "won"), (0, 90, "lost")):
            match = MatchRound()
            match.start(10)
            result = match.update(21.5, own, opponent)
            self.assertEqual((result.outcome, result.reason), (outcome, "ko"))
            self.assertFalse(match.running)
            self.assertEqual(match.remaining(100), 78.5)

    def test_only_a_pending_predeadline_impact_can_resolve_at_timeout(self):
        match = MatchRound()
        match.start(100)
        self.assertTrue(match.allows_defense_update(189, None))
        self.assertFalse(match.allows_defense_update(190, None))
        self.assertFalse(match.allows_defense_update(190, 190))
        self.assertTrue(match.allows_defense_update(190, 189.99))
        match.update(190, 100, 100)
        self.assertFalse(match.allows_defense_update(191, 189.99))
