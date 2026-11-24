"""펀치가 인식됐지만 화면 지연으로 게임에서 빠지는 문제의 회귀 검사."""

import unittest

from punch_detector import PunchEvent
from punch_delivery import PunchDelivery, dispatch_punch
from sandbag_session import SandbagSession


class DeliveryTests(unittest.TestCase):
    def setUp(self):
        self.session = SandbagSession()

    def send(self, side="left", phase="extended", cycle=1, captured=10, recognized=10.1,
             now=10.11, started=9, hp=100):
        delivery = PunchDelivery(PunchEvent(side, phase, captured, cycle), recognized)
        return dispatch_punch(self.session, delivery, now, started, hp)

    def test_cross_recognized_after_slow_inference_is_applied(self):
        result = self.send(recognized=10.8, now=10.81)
        self.assertTrue(result.hit)
        self.assertEqual(self.session.hits, {"left": 1, "right": 0})

    def test_jab_and_cross_follow_same_delivery_rule(self):
        self.assertTrue(self.send("right").hit)
        self.assertTrue(self.send("left").hit)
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

    def test_both_arms_in_same_frame_are_each_applied(self):
        for side in ("left", "right"):
            self.assertTrue(self.send(side).hit)
        self.assertEqual(self.session.total, 2)

    def test_before_game_start_is_explicitly_rejected(self):
        self.assertEqual(self.send(started=None).reason, "not_started")

    def test_previous_game_capture_cannot_score_after_restart(self):
        self.assertEqual(self.send(started=10.05).reason, "before_start")

    def test_game_over_is_explicitly_rejected(self):
        self.assertEqual(self.send(hp=0).reason, "game_over")

    def test_invalid_timestamp_is_rejected(self):
        self.assertEqual(self.send(recognized=float("nan")).reason, "invalid_time")


if __name__ == "__main__":
    unittest.main()
