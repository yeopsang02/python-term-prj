"""첫 다운의 시간별 부활, 경기 시계 정지와 재개 뒤 입력 경계를 확인한다."""

from contextlib import redirect_stdout
import io
from types import SimpleNamespace
import unittest

from boxing_scene import BoxingAnimation
from defense_practice import DefensePractice, DefenseSample
from knockout_animation import GET_UP_SECONDS, KO_FALL_SECONDS
from match_round import MatchRound
from opponent_evasion import OpponentEvasion
from play_sandbag import update_match_flow
from punch_delivery import PunchDelivery, dispatch_punch
from punch_detector import PunchEvent
from sandbag_session import SandbagSession


class GroggyRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.session, self.animation, self.defense = SandbagSession(), BoxingAnimation(), DefensePractice()
        self.match, self.evasion = MatchRound(), OpponentEvasion()
        self.match.start(0)
        self.defense.start(0)

    def tick(self, now):
        with redirect_stdout(io.StringIO()):
            return update_match_flow(self.session, self.animation, self.defense, self.match, self.evasion, now)

    def down(self, now):
        self.session.opponent_hp = 0
        self.assertIsNone(self.tick(now))

    def revive(self):
        groggy = self.session.groggy
        count_at = groggy.count_started_at
        self.tick(count_at)
        rise_at = count_at + groggy.wait_seconds
        self.tick(rise_at)
        resumed_at = rise_at + GET_UP_SECONDS
        self.tick(resumed_at)
        return resumed_at

    def test_remaining_time_selects_six_seconds_twenty_hp_or_eight_seconds_ten_hp(self):
        for remaining, wait, hp in ((80, 6, 20), (40.01, 6, 20), (40, 6, 20), (35, 6, 20),
                                    (30, 6, 20), (29.99, 8, 10), (10, 8, 10), (1, 8, 10)):
            with self.subTest(remaining=remaining):
                self.setUp()
                self.down(90 - remaining)
                groggy = self.session.groggy
                self.assertEqual((groggy.wait_seconds, groggy.revive_hp), (wait, hp))
                resume = self.revive()
                self.assertEqual(self.session.opponent_hp, hp)
                self.assertTrue(self.match.running)
                self.assertFalse(self.match.paused)
                self.assertAlmostEqual(self.match.remaining(resume), remaining)
                self.assertTrue(groggy.fight_visible(resume))
                self.assertFalse(groggy.fight_visible(resume + 1.1))

    def test_countdown_starts_after_fall_and_keeps_ten_nine_eight_in_real_seconds(self):
        self.down(10)
        groggy = self.session.groggy
        self.assertEqual(groggy.phase, "DOWN")
        self.assertAlmostEqual(groggy.count_started_at, 10 + KO_FALL_SECONDS)
        self.assertIsNone(groggy.countdown(10))
        self.tick(groggy.count_started_at)
        for elapsed, expected in ((0, 10), (.9, 10), (1, 9), (2, 8), (5, 5)):
            self.assertEqual(groggy.countdown(groggy.count_started_at + elapsed), expected)
        self.tick(groggy.count_started_at + 5.999)
        self.assertEqual(self.session.opponent_hp, 0)
        self.tick(groggy.count_started_at + 6)
        self.assertEqual(groggy.phase, "RISING")
        self.assertEqual(self.session.opponent_hp, 0)
        self.assertTrue(self.match.paused)

    def test_clock_is_frozen_through_fall_count_and_standing_then_resumes_once(self):
        self.down(50)
        self.assertFalse(self.defense.armed)
        for now in (50.1, 51, 55):
            self.tick(now)
            self.assertEqual(self.match.remaining(now), 40)
            self.assertFalse(self.match.allows_defense_update(now, 50))
        resume = self.revive()
        self.assertEqual(self.match.remaining(resume), 40)
        self.assertEqual(self.match.remaining(resume + 1), 39)
        self.assertTrue(self.defense.armed)
        self.assertEqual(self.defense.next_at, resume + self.defense.cooldown)
        self.assertIsNone(self.match.result)

    def test_second_down_is_final_ko_without_second_revival(self):
        self.down(10)
        resume = self.revive()
        self.session.opponent_hp = 0
        result = self.tick(resume + 2)
        self.assertEqual((result.outcome, result.reason), ("won", "ko"))
        self.assertFalse(self.session.groggy.active)
        self.assertFalse(self.match.running)
        self.assertIsNotNone(self.animation.knockout.started_at)

    def test_player_ko_and_expired_clock_do_not_grant_an_opponent_revival(self):
        self.defense.hp = 0
        self.session.opponent_hp = 0
        self.assertEqual(self.tick(10).reason, "ko")
        self.assertFalse(self.session.groggy.used)
        self.setUp()
        self.session.opponent_hp = 0
        self.assertIsNotNone(self.tick(90))
        self.assertFalse(self.session.groggy.used)

    def test_hits_during_down_or_delayed_from_down_cannot_damage_revived_opponent(self):
        self.down(10)
        event = PunchEvent("left", "extended", 11, 1, "hook")
        self.assertFalse(self.session.consume(event))
        resume = self.revive()
        delivery = PunchDelivery(event, resume + .01)
        self.assertFalse(dispatch_punch(self.session, delivery, resume + .01, 0, 100).hit)
        self.assertEqual(self.session.opponent_hp, 20)
        event = PunchEvent("left", "extended", resume + .1, 2, "hook")
        self.assertTrue(dispatch_punch(self.session, PunchDelivery(event, resume + .1), resume + .1, 0, 100).hit)
        self.assertEqual(self.session.opponent_hp, 10)

    def test_last_punch_visual_contact_precedes_count_and_old_defense_is_cleared_on_resume(self):
        self.animation.hit("left", 10, "hook")
        contact = self.animation.pending_impacts[-1][0]
        self.down(10)
        self.assertEqual(self.session.groggy.count_started_at, contact + KO_FALL_SECONDS)
        self.defense.observe(DefenseSample(12, True, True))
        self.revive()
        self.assertFalse(self.defense.samples)
        self.assertIsNone(self.animation.ko_sprite)
        self.assertIsNone(self.animation.knockout.started_at)

    def test_reset_restores_the_single_revival_and_clock(self):
        self.down(60)
        fresh, match = SandbagSession(), MatchRound()
        self.assertFalse(fresh.groggy.used)
        self.assertFalse(fresh.groggy.active)
        self.assertFalse(match.paused)
        self.assertEqual(match.remaining(100), 90)

    def test_down_blocks_new_visual_punches_while_finishing_the_last_punch(self):
        self.animation.hit("left", 10, "hook")
        self.down(10)
        contact = self.animation.knockout.started_at
        status = SimpleNamespace(state="EXTENDED", kind="uppercut")
        self.assertAlmostEqual(self.animation.player_punch("left", status, contact).extension, 1)
        self.assertFalse(self.animation.player_punch("right", status, contact + .1).active)
        self.assertFalse(self.animation.player_punch("left", status, contact + 2).active)


class PausedRoundTests(unittest.TestCase):
    def test_pause_does_not_move_capture_origin_and_deadline_excludes_pause(self):
        match = MatchRound()
        match.start(100)
        match.pause(150)
        match.pause(152)
        self.assertEqual(match.remaining(300), 40)
        self.assertIsNone(match.update(300, 100, 0))
        match.resume(160)
        match.resume(165)
        self.assertEqual((match.started_at, match.deadline, match.remaining(160)), (100, 200, 40))
        self.assertIsNone(match.update(199.999, 100, 20))
        self.assertEqual(match.update(200, 100, 20).elapsed, 90)


if __name__ == "__main__":
    unittest.main()
