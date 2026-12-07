"""펀치가 인식됐지만 화면 지연으로 게임에서 빠지는 문제의 회귀 검사."""

import unittest

from defense_practice import DefensePractice, DefenseSample
from punch_detector import PunchEvent
from punch_delivery import PunchDelivery, dispatch_punch
from sandbag_session import SandbagSession


class DeliveryTests(unittest.TestCase):
    def setUp(self):
        self.session = SandbagSession()

    def send(self, side="left", phase="extended", cycle=1, captured=10, recognized=None,
             now=None, started=9, hp=100, kind="straight"):
        recognized = captured + .10 if recognized is None else recognized
        now = captured + .11 if now is None else now
        delivery = PunchDelivery(PunchEvent(side, phase, captured, cycle, kind), recognized)
        return dispatch_punch(self.session, delivery, now, started, hp)

    def test_cross_recognized_after_slow_inference_is_applied(self):
        result = self.send(recognized=10.8, now=10.81)
        self.assertTrue(result.hit)
        self.assertEqual(self.session.hits, {"left": 1, "right": 0})

    def test_jab_and_cross_follow_same_delivery_rule(self):
        self.assertTrue(self.send("right").hit)
        self.assertTrue(self.send("left", captured=11).hit)
        self.assertEqual(self.session.hits, {"left": 1, "right": 1})

    def test_long_camera_processing_is_not_treated_as_queue_backlog(self):
        self.assertTrue(self.send(captured=10, recognized=11.2, now=11.21).hit)

    def test_actual_old_queue_event_is_rejected(self):
        self.assertEqual(self.send(now=11).reason, "queue_expired")
        self.assertEqual(self.session.total, 0)

    def test_duplicate_cross_cannot_add_a_second_hit(self):
        self.assertTrue(self.send().hit)
        self.assertFalse(self.send().hit)
        self.assertEqual(self.session.hits["left"], 1)

    def test_return_after_delayed_cross_updates_return_without_new_hit(self):
        self.send(recognized=10.8, now=10.81)
        result = self.send(phase="returned", captured=11, recognized=11.1, now=11.11)
        self.assertEqual(result.reason, "returned")
        self.assertEqual((self.session.hits["left"], self.session.returns["left"]), (1, 1))

    def test_two_evaluations_from_the_same_frame_cannot_deal_damage_twice(self):
        self.assertTrue(self.send("right").hit)
        self.assertFalse(self.send("left").hit)
        self.assertEqual((self.session.total, self.session.opponent_hp), (1, 95))

    def test_before_game_start_is_explicitly_rejected(self):
        self.assertEqual(self.send(started=None).reason, "not_started")
        self.assertEqual(self.session.opponent_hp, 100)

    def test_previous_game_capture_cannot_score_after_restart(self):
        self.assertEqual(self.send(started=10.05).reason, "before_start")

    def test_game_over_is_explicitly_rejected(self):
        self.assertEqual(self.send(hp=0).reason, "game_over")

    def test_invalid_timestamp_is_rejected(self):
        self.assertEqual(self.send(recognized=float("nan")).reason, "invalid_time")

    def test_only_a_new_hit_damages_the_opponent_by_punch_type(self):
        for i, (cycle, side, kind, damage, hp) in enumerate((
            (1, "right", "straight", 5, 95),
            (1, "left", "straight", 5, 90),
            (2, "left", "hook", 10, 80),
            (2, "right", "uppercut", 10, 70),
        )):
            hit = self.send(side=side, cycle=cycle, kind=kind, captured=10 + i)
            self.assertEqual((hit.damage, self.session.opponent_hp), (damage, hp))
            self.assertEqual(self.send(side=side, cycle=cycle, kind=kind, captured=10 + i).damage, 0)
            self.assertEqual(self.send(side=side, cycle=cycle, kind=kind, phase="returned", captured=10.5 + i).damage, 0)
            self.assertEqual(self.session.opponent_hp, hp)

    def test_knockout_caps_the_damage_and_rejects_further_hits(self):
        for cycle in range(1, 20):
            self.send(cycle=cycle, captured=10 + cycle)
        self.assertEqual(self.session.opponent_hp, 5)
        self.assertEqual(self.send(cycle=20, kind="hook", captured=30).damage, 5)
        self.assertTrue(self.session.opponent_defeated)
        self.assertEqual(self.send(cycle=21, kind="uppercut").reason, "opponent_ko")
        self.assertEqual(self.send(cycle=20, kind="hook", phase="returned").reason, "returned")
        self.assertEqual((self.session.opponent_hp, self.session.total), (0, 20))
        self.assertEqual(SandbagSession().opponent_hp, 100)

    def test_finishing_a_match_cancels_an_incoming_attack(self):
        defense = DefensePractice()
        defense.start(0)
        defense.observe(DefenseSample(2, True, False))
        defense.update(2)
        self.assertEqual(defense.phase, "WINDUP")
        defense.finish()
        for now in (3, 4, 7, 10):
            defense.observe(DefenseSample(now, True, False))
            self.assertIsNone(defense.update(now))
        self.assertEqual((defense.hp, defense.attack, defense.impact_at), (100, 1, None))


if __name__ == "__main__":
    unittest.main()
