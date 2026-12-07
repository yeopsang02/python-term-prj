import unittest

from defense_practice import DefenseResult
from opponent_evasion import OpponentEvasion
from punch_delivery import PunchDelivery, dispatch_punch
from punch_detector import PunchEvent
from sandbag_session import COUNTER_SECONDS, SandbagSession


class CounterAndEvasionTests(unittest.TestCase):
    def setUp(self):
        self.session = SandbagSession()
        self.opponent = OpponentEvasion()

    def strike(self, at, cycle=1, kind="straight", recognized_at=None):
        recognized_at = at if recognized_at is None else recognized_at
        event = PunchEvent("right", "extended", at, cycle, kind)
        return dispatch_punch(self.session, PunchDelivery(event, recognized_at), recognized_at, 1, 100,
                              opponent_evading=self.opponent.dodges_at(at))

    def dodge(self, impact_at=10):
        self.session.record_defense(DefenseResult(1, impact_at, False, 0, 100, evaded=True))

    def test_first_landed_punch_after_dodge_gets_bonus(self):
        self.dodge()
        self.assertFalse(self.session.counter_open(10))
        prior = self.strike(9.9, recognized_at=10.25)
        counter = self.strike(10.3, cycle=2, recognized_at=12)
        follow_up = self.strike(10.45, cycle=3, kind="uppercut", recognized_at=12)
        self.assertEqual((prior.damage, counter.damage, follow_up.damage), (5, 10, 10))
        self.assertFalse(prior.counter)
        self.assertTrue(counter.counter)
        self.assertFalse(follow_up.counter)
        self.assertEqual(self.session.counter_hits, 1)

    def test_hook_counter_and_window_expiry(self):
        self.dodge()
        counter = self.strike(10 + COUNTER_SECONDS - .01, kind="hook")
        self.assertEqual(counter.damage, 15)
        self.dodge(20)
        late = self.strike(20 + COUNTER_SECONDS, cycle=2, kind="uppercut")
        self.assertEqual(late.damage, 10)
        self.assertFalse(late.counter)

    def test_block_and_failed_dodge_do_not_open_counter(self):
        for result in (DefenseResult(1, 10, True, 0, 100), DefenseResult(2, 11, False, 10, 90)):
            self.session.record_defense(result)
            self.assertFalse(self.session.counter_open(result.impact_at))

    def test_evaded_punch_changes_no_hp_and_cannot_be_replayed(self):
        self.opponent.consider(10, 12, 3, False)
        move = self.opponent.windows[-1]
        self.dodge(10.1)
        missed = self.strike(move.starts_at, recognized_at=12)
        self.assertEqual((missed.hit, missed.reason, missed.damage), (False, "opponent_evaded", 0))
        self.assertEqual((self.session.opponent_hp, self.session.total), (100, 0))
        duplicate = self.strike(move.ends_at)
        self.assertEqual(duplicate.reason, "duplicate_or_unmatched")
        counter = self.strike(move.ends_at + .01, cycle=2, kind="uppercut")
        self.assertEqual((counter.damage, counter.counter, self.session.opponent_evades), (15, True, 1))

    def test_evade_only_scheduled_with_idle_time_and_no_counter(self):
        self.opponent.consider(10, 12, 2, False)
        self.opponent.consider(10, 12, 3, True)
        self.opponent.consider(10, 10.6, 3, False)
        self.assertFalse(self.opponent.windows)
        self.opponent.consider(10, 12, 3, False)
        move = self.opponent.windows[-1]
        self.assertEqual(self.opponent.phase(10), "tell")
        self.assertFalse(self.opponent.dodges_at(move.starts_at - .01))
        self.assertTrue(self.opponent.dodges_at(move.starts_at))
        self.assertFalse(self.opponent.dodges_at(move.ends_at))
        self.assertEqual(self.opponent.phase(move.ends_at), "recover")
        self.assertLess(self.opponent.offset(move.starts_at + .1)[0], 0)
        self.assertEqual(self.opponent.offset(move.recovery_ends_at), (0, 0))
        self.opponent.consider(10.3, 12, 6, False)
        self.opponent.consider(11, 12, 5, False)
        self.assertEqual(len(self.opponent.windows), 1)
        self.opponent.consider(11, 12, 6, False)
        next_move = self.opponent.windows[-1]
        self.assertGreater(self.opponent.offset(next_move.starts_at + .1)[0], 0)
        self.assertTrue(self.opponent.dodges_at(move.starts_at))
