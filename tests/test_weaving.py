"""더킹과 위빙의 낮은 중앙 통과를 같은 판정기에 연결한다."""

import unittest

from dodge_detector import DodgeDetector, HeadObservation
from defense_practice import DefensePractice, defense_sample
from guard_detector import GuardStatus
from sandbag_session import KeyboardInput


class WeavingTests(unittest.TestCase):
    def setUp(self):
        self.detector = DodgeDetector()
        self.now, self.events, self.sign, self.step = 0.0, [], 1, .05
        self.feed(0, 0, 20)

    def feed(self, x, y=0, frames=1):
        for _ in range(frames):
            self.now += self.step
            observation = None if x is None else HeadObservation(320 + x * 200 * self.sign, 200,
                                                                  self.sign, 200 + y * 200)
            self.events.extend(self.detector.update(self.now, observation))

    def start(self, side=1):
        self.feed(side * .34, 0, 5)
        self.feed(side * .34, .22, 3)
        self.feed(side * .12, .22, 2)
        self.feed(0, .22, 2)

    def finish(self, side=-1):
        self.feed(side * .34, .22, 4)
        self.feed(side * .34, 0, 5)

    def weaves(self):
        return [e for e in self.events if e.kind == "weave"]

    def test_low_center_is_active_before_weave_is_completed(self):
        self.start()
        status = self.detector.snapshot()
        self.assertEqual(status.state, "CENTER")
        self.assertTrue(status.active and status.weaving)
        self.assertEqual(self.weaves(), [])
        self.assertTrue(defense_sample(GuardStatus(self.now, True), status).evading)

    def test_left_to_right_counts_only_after_arriving_and_rising(self):
        self.start()
        self.feed(-.34, .22, 4)
        self.assertEqual(self.weaves(), [])
        self.feed(-.34, 0, 10)
        self.assertEqual([(e.start_side, e.side) for e in self.weaves()], [("left", "right")])
        self.assertFalse(self.detector.snapshot().weaving)
        self.assertEqual(self.detector.motions["weave_left_to_right"], 1)

    def test_rising_as_head_arrives_at_opposite_edge_waits_for_position_confirmation(self):
        self.start()
        self.feed(-.34, 0, 6)
        self.assertEqual([(e.start_side, e.side) for e in self.weaves()], [("left", "right")])

    def test_both_directions_can_follow_each_other(self):
        self.start()
        self.finish()
        self.start(-1)
        self.finish(1)
        self.assertEqual([(e.start_side, e.side) for e in self.weaves()],
                         [("left", "right"), ("right", "left")])

    def test_upright_crossing_does_not_turn_center_into_evasion(self):
        self.feed(.34, 0, 5)
        self.feed(0, 0, 4)
        self.assertFalse(self.detector.snapshot().active)
        self.feed(-.34, 0, 5)
        self.assertEqual(self.weaves(), [])

    def test_center_crouch_without_side_origin_is_not_a_weave(self):
        self.feed(0, .3, 12)
        self.assertFalse(self.detector.snapshot().active)
        self.assertEqual(self.weaves(), [])

    def test_side_history_expires_after_standing_in_center(self):
        self.feed(.34, 0, 5)
        self.feed(0, 0, 14)
        self.feed(0, .22, 5)
        self.assertFalse(self.detector.snapshot().active)

    def test_rising_in_center_ends_evasion_without_future_credit(self):
        self.start()
        self.feed(0, 0)
        self.assertFalse(self.detector.snapshot().active)
        self.finish()
        self.assertEqual(self.weaves(), [])

    def test_low_center_hold_times_out_and_does_not_rearm_itself(self):
        self.start()
        self.feed(0, .22, 45)
        self.assertFalse(self.detector.snapshot().active)
        self.feed(0, .22, 10)
        self.assertFalse(self.detector.snapshot().active)

    def test_tracking_loss_immediately_breaks_bridge(self):
        self.start()
        self.feed(None)
        self.assertFalse(self.detector.snapshot().active)
        self.feed(0, .22, 4)
        self.assertFalse(self.detector.snapshot().active)
        self.finish()
        self.assertEqual(self.weaves(), [])

    def test_long_frame_gap_does_not_join_two_paths(self):
        self.start()
        self.now += 1
        self.feed(0, .22, 4)
        self.assertFalse(self.detector.snapshot().active)
        self.finish()
        self.assertEqual(self.weaves(), [])

    def test_one_low_frame_cannot_create_bridge(self):
        self.feed(.34, 0, 5)
        self.feed(0, .5)
        self.feed(0, 0, 3)
        self.assertFalse(self.detector.snapshot().active)
        self.finish()
        self.assertEqual(self.weaves(), [])

    def test_small_dip_does_not_duck_or_bridge_center(self):
        self.feed(.34, .08, 5)
        self.assertFalse(self.detector.snapshot().active)
        self.feed(0, .08, 5)
        self.assertFalse(self.detector.snapshot().active)

    def test_weave_direction_uses_anatomical_axis_when_camera_axis_reverses(self):
        self.detector, self.now, self.events, self.sign = DodgeDetector(), 0, [], -1
        self.feed(0, 0, 20)
        self.start()
        self.finish()
        self.assertEqual([(e.start_side, e.side) for e in self.weaves()], [("left", "right")])

    def test_path_also_works_with_low_and_high_camera_frame_rates(self):
        for step in (1 / 30, 1 / 10):
            with self.subTest(step=step):
                self.detector, self.now, self.events, self.step = DodgeDetector(), 0, [], step
                self.feed(0, 0, 30)
                self.start()
                self.finish()
                self.assertEqual(len(self.weaves()), 1)

    def test_a_held_duck_can_be_the_origin_in_either_direction(self):
        for side, origin, destination in ((1, "left", "right"), (-1, "right", "left")):
            with self.subTest(origin=origin):
                self.setUp()
                self.feed(side * .34, .22, 45)
                status = self.detector.snapshot()
                self.assertTrue(status.active)
                self.assertFalse(status.weaving)
                self.feed(side * .12, .22, 2)
                self.feed(0, .22, 2)
                sample = defense_sample(GuardStatus(self.now, True), self.detector.snapshot())
                self.assertTrue(sample.weaving)
                self.assertEqual(sample.evade_side, destination)
                self.finish(-side)
                self.assertEqual([(e.start_side, e.side) for e in self.weaves()], [(origin, destination)])

    def test_two_frames_at_a_shorter_low_edge_are_enough_to_start(self):
        for step in (.10, .05, 1 / 30):
            with self.subTest(step=step):
                self.setUp()
                self.step = step
                self.feed(.24, .22, 2)
                self.assertFalse(self.detector.snapshot().active)
                self.feed(.12, .22)
                self.feed(0, .22)
                self.assertTrue(self.detector.snapshot().weaving)
                self.feed(-.24, .22, 3)
                self.feed(-.24, 0, 6)
                self.assertEqual([(e.start_side, e.side) for e in self.weaves()], [("left", "right")])

    def test_one_false_edge_sample_cannot_start_a_weave_from_center(self):
        self.feed(.34, .22)
        self.feed(0, .22, 4)
        self.assertFalse(self.detector.snapshot().active)
        self.finish()
        self.assertEqual(self.weaves(), [])

    def test_a_quick_low_cross_can_skip_a_camera_frame_at_center(self):
        self.feed(.34, .22, 5)
        self.feed(-.34, .22, 3)
        self.assertTrue(self.detector.snapshot().weaving)
        self.feed(-.34, 0, 6)
        self.assertEqual([(e.start_side, e.side) for e in self.weaves()], [("left", "right")])


class KeyboardWeavingTests(unittest.TestCase):
    def test_keyboard_duck_can_turn_into_a_full_weave(self):
        keyboard, now, events, low_center_seen = KeyboardInput(10), 10, [], False
        for frames, held in ((26, {"left": True, "down": True}),
                             (20, {"right": True, "down": True}), (15, {"right": True})):
            for _ in range(frames):
                now += .02
                events.extend(keyboard.update_dodge(now, .02, held))
                status = keyboard.dodge_detector.snapshot()
                low_center_seen |= status.state == "CENTER" and status.weaving and status.active
        self.assertTrue(low_center_seen)
        self.assertEqual([(e.start_side, e.side) for e in events if e.kind == "weave"], [("left", "right")])


class WeavingImpactTests(unittest.TestCase):
    def test_real_low_center_and_rising_feed_the_same_attack_verdict(self):
        for rising, guard, expected in ((False, False, "dodged"), (False, True, "dodged"),
                                         (True, False, "hit"), (True, True, "blocked")):
            with self.subTest(rising=rising, guard=guard):
                detector, game, results, events = DodgeDetector(), DefensePractice(), [], []
                for index in range(101):
                    now = index * .05
                    x, y = 0, 0
                    if 3.25 <= now < 3.65:
                        x, y = .34, .22 if now >= 3.5 else 0
                    elif 3.65 <= now < 4.15:
                        x, y = 0, 0 if rising and now >= 3.9 else .22
                    elif now >= 4.15:
                        x, y = -.34, .22 if now < 4.4 else 0
                    events.extend(detector.update(now, HeadObservation(320 + x * 200, 200, y=200 + y * 200)))
                    game.observe(defense_sample(GuardStatus(now, True, guard, guard), detector.snapshot()))
                    if index == 20:
                        game.start(now)
                    result = game.update(now)
                    if result:
                        self.assertEqual([e for e in events if e.kind == "weave"], [])
                        results.append(result.outcome)
                self.assertEqual(results, [expected])
                self.assertEqual(game.evades + game.blocks + game.hits, 1)


if __name__ == "__main__":
    unittest.main()
