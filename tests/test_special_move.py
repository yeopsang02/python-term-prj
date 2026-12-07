"""실제 방어 집계·새 촬영 프레임·자동 콤보의 접촉 시점을 검증한다."""

from contextlib import redirect_stdout
import io
from types import SimpleNamespace
import unittest

from boxing_scene import BoxingAnimation
from defense_practice import DefensePractice, DefenseResult, DefenseSample, OpponentAttack
from match_round import MatchRound
from opponent_evasion import EVADE_TELL, EvadeWindow, OpponentEvasion
from play_sandbag import resolve_opponent_attack, update_special_move
from punch_detector import PunchEvent
from sandbag_session import SandbagSession
from special_move import COMBO, SPECIAL_INTRO_SECONDS, SPECIAL_TIMINGS, left_v_sign


class SpecialFixture(unittest.TestCase):
    def setUp(self):
        self.session = SandbagSession()
        self.special = self.session.special

    def charge(self):
        for index in range(4):
            self.session.record_defense(DefenseResult(index + 1, index + 1, False, 0, 100, evaded=True))

    def activate(self, at=10):
        self.assertFalse(self.special.observe_trigger(at, True, at, running=True))
        self.assertTrue(self.special.observe_trigger(at + .3, True, at + .3, running=True))


class SpecialMoveTests(SpecialFixture):
    def test_only_four_distinct_successful_defenses_charge_and_gauge_caps(self):
        block = DefenseResult(1, 1, True, 0, 100)
        hit = DefenseResult(2, 2, False, 10, 90)
        for result in (block, hit):
            self.session.record_defense(result)
        self.assertEqual(self.special.charge, 0)
        for index in range(3, 8):
            result = DefenseResult(index, index, False, 0, 90, evaded=True, weaving=index % 2 == 0)
            self.session.record_defense(result)
            self.session.record_defense(result)
            self.assertEqual(self.special.charge, min(4, index - 2))
        self.assertTrue(self.special.ready)
        self.activate()
        self.assertEqual((self.special.charge, self.special.uses), (0, 1))

    def test_only_left_v_sign_can_trigger_and_partial_charge_still_cannot_activate(self):
        victory = SimpleNamespace(gesture="Victory", confidence=.90)
        for hands in ({}, {"right": victory},
                      {"left": SimpleNamespace(gesture="Open_Palm", confidence=.95)},
                      {"left": SimpleNamespace(gesture="Closed_Fist", confidence=.95)},
                      {"left": SimpleNamespace(gesture="Victory", confidence=.59)},
                      {"left": SimpleNamespace(gesture="Victory", confidence=float("nan"))}):
            self.assertFalse(left_v_sign(hands))
        self.assertTrue(left_v_sign({"left": victory}))
        self.assertTrue(left_v_sign({"left": SimpleNamespace(gesture="Victory", confidence=.60)}))
        self.special.charge = 3
        for at in (10, 10.3, 10.6):
            self.assertFalse(self.special.observe_trigger(at, True, at, running=True))
        self.assertFalse(self.special.active)

    def test_left_v_sign_without_right_hand_activates_when_charged(self):
        self.charge()
        hands = {"left": SimpleNamespace(gesture="Victory", confidence=.85)}
        self.assertFalse(self.special.observe_trigger(10, left_v_sign(hands), 10, running=True))
        self.assertTrue(self.special.observe_trigger(10.3, left_v_sign(hands), 10.3, running=True))
        self.assertEqual((self.special.uses, self.special.charge), (1, 0))

    def test_same_camera_frame_stale_frame_or_tracking_gap_cannot_fill_hold(self):
        self.charge()
        for now in (10, 10.1, 10.3, 10.6):
            self.assertFalse(self.special.observe_trigger(10, True, now, running=True))
        self.assertFalse(self.special.observe_trigger(10.7, True, 10.7, running=True))
        self.assertFalse(self.special.observe_trigger(11.3, True, 11.3, running=True))
        self.assertFalse(self.special.observe_trigger(11.4, False, 11.4, running=True))
        self.assertFalse(self.special.observe_trigger(11.5, True, 11.5, running=True))
        self.assertTrue(self.special.observe_trigger(11.8, True, 11.8, running=True))

    def test_before_start_and_nonfinite_samples_cannot_activate(self):
        self.charge()
        for at in (10, 11, float("nan"), float("inf")):
            self.assertFalse(self.special.observe_trigger(at, True, at, running=False))
        self.assertFalse(self.special.observe_trigger(float("nan"), True, 12, running=True))
        self.assertFalse(self.special.observe_trigger(13, True, 12, running=True))
        self.activate(14)

    def test_stall_does_not_launch_or_hit_multiple_steps_at_once(self):
        self.charge()
        self.activate()
        self.assertFalse(self.special.advance(10.3, running=True))
        self.assertEqual(self.special.advance(10.3 + SPECIAL_INTRO_SECONDS + .01, running=True)[0].phase, "launch")
        self.assertEqual(self.special.advance(20, running=True)[0].phase, "contact")
        self.assertEqual(self.special.advance(20.01, running=True)[0].phase, "returned")
        self.assertEqual(self.special.advance(20.02, running=True)[0].kind, "hook")
        self.assertFalse(self.special.advance(20.02, running=True))


class SpecialGameTests(SpecialFixture):
    def setUp(self):
        super().setUp()
        self.animation = BoxingAnimation()
        self.match = MatchRound()
        self.match.start(0)

    def tick(self, now, *, trigger=True, hp=100):
        with redirect_stdout(io.StringIO()):
            update_special_move(self.session, self.animation, self.match, now, hp, now, trigger)

    def test_actual_opponent_attacks_charge_only_when_evaded(self):
        defense = DefensePractice((OpponentAttack("cross", "right"),))
        defense.start(0)
        for count in range(1, 5):
            now = defense.next_at
            defense.observe(DefenseSample(now, True, False))
            resolve_opponent_attack(defense, self.match, self.session, now)
            at = defense.impact_at
            defense.observe(DefenseSample(at, True, False, True, "left"))
            result = resolve_opponent_attack(defense, self.match, self.session, at)
            self.assertTrue(result.evaded)
            self.assertEqual((defense.evades, self.special.charge), (count, count))
            now = defense.result_until + .01
            defense.observe(DefenseSample(now, True, False))
            resolve_opponent_attack(defense, self.match, self.session, now)
            defense.observe(DefenseSample(now + .01, True, False))
            resolve_opponent_attack(defense, self.match, self.session, now + .01)
        self.assertTrue(self.special.ready)

    def test_combo_animates_and_damages_in_order_then_recharges(self):
        self.charge()
        self.tick(10)
        self.tick(10.3)
        self.assertEqual(self.session.opponent_hp, 100)
        self.assertIsNone(self.animation.punches["left"].started_at)
        self.tick(10.3 + SPECIAL_INTRO_SECONDS + .01)
        self.assertEqual(self.animation.punches["left"].kind, "uppercut")
        neutral = SimpleNamespace(state="EXTENDED", kind="straight")
        self.animation.player_punch("right", neutral, 11.17)
        self.assertIsNone(self.animation.punches["right"].started_at)
        contacts = []
        previous_hp = 100
        for index in range(1, 301):
            now = 10.3 + SPECIAL_INTRO_SECONDS + .01 + index / 60
            step = self.special.step
            self.tick(now)
            if self.session.opponent_hp != previous_hp:
                contacts.append(COMBO[step])
                self.assertAlmostEqual(self.animation.player_punch(COMBO[step][0], neutral, now).extension, 1, places=2)
                previous_hp = self.session.opponent_hp
            self.animation.update(1 / 60, now)
        self.assertEqual(contacts, list(COMBO))
        self.assertEqual(self.session.opponent_hp, 75)
        self.assertEqual(self.session.hits, {"left": 2, "right": 1})
        self.assertEqual(self.session.returns, self.session.hits)
        self.assertEqual(self.session.by_kind["left"], {"straight": 1, "hook": 0, "uppercut": 1})
        self.assertFalse(self.special.active)
        self.assertEqual((self.special.charge, self.special.uses), (0, 1))
        for index in range(4):
            self.session.record_defense(DefenseResult(index + 5, 16 + index, False, 0, 100, evaded=True))
        self.tick(20)
        self.tick(20.3)
        self.assertEqual(self.special.uses, 2)

    def test_normal_input_and_late_input_from_combo_cannot_add_hits(self):
        self.charge()
        self.tick(10)
        self.tick(10.3)
        event = PunchEvent("right", "extended", 10.5, 1, "hook")
        self.assertFalse(self.session.consume(event))
        for index in range(1, 301):
            self.tick(10.3 + index / 60)
        self.assertFalse(self.session.consume(event))
        self.assertTrue(self.session.consume(PunchEvent("right", "extended", 16, 2, "hook")))
        self.assertEqual(self.session.opponent_hp, 65)

    def test_ko_deadline_and_player_death_stop_remaining_contacts(self):
        for end in ("opponent_ko", "deadline", "player_ko"):
            with self.subTest(end=end):
                self.setUp()
                self.charge()
                if end == "opponent_ko":
                    self.session.opponent_hp = 5
                self.tick(10)
                self.tick(10.3)
                self.tick(10.3 + SPECIAL_INTRO_SECONDS + .01)
                if end == "opponent_ko":
                    self.tick(11.8)
                    self.assertEqual(self.session.opponent_hp, 0)
                self.tick(self.match.deadline if end == "deadline" else 11.9, hp=0 if end == "player_ko" else 100)
                self.assertFalse(self.special.active)
                before = self.session.opponent_hp
                self.tick(self.match.deadline + 1, hp=0 if end == "player_ko" else 100)
                self.assertEqual(self.session.opponent_hp, before)
                self.assertFalse(any(impact[0] >= self.match.deadline for impact in self.animation.pending_impacts))

    def test_reset_clears_charge_combo_and_pending_actions(self):
        self.charge()
        self.tick(10)
        self.tick(10.3)
        self.session = SandbagSession()
        self.animation = BoxingAnimation()
        self.tick(10.6)
        self.assertEqual((self.session.special.charge, self.session.special.uses, self.session.total), (0, 0, 0))
        self.assertFalse(self.animation.pending_impacts)


class SpecialInterruptionTests(SpecialFixture):
    def setUp(self):
        super().setUp()
        self.charge()
        self.animation, self.match, self.opponent = BoxingAnimation(), MatchRound(), OpponentEvasion()
        self.match.start(0)

    def tick(self, now):
        with redirect_stdout(io.StringIO()):
            interrupted = update_special_move(self.session, self.animation, self.match, now, 100, now, True,
                                              opponent_evasion=self.opponent)
        self.animation.update(1 / 60, now)
        return interrupted

    def test_evading_during_intro_each_punch_or_recovery_stops_all_remaining_hits(self):
        for dodge_at, expected_hp in ((10.55, 100), (11.5, 100), (11.85, 90), (12.7, 90), (13.8, 80)):
            with self.subTest(dodge_at=dodge_at):
                self.setUp()
                self.opponent.windows.append(EvadeWindow(dodge_at - EVADE_TELL, -1))
                self.tick(10)
                self.tick(10.3)
                interruptions = 0
                for index in range(1, 361):
                    interruptions += self.tick(10.3 + index / 60)
                self.assertEqual(interruptions, 1)
                self.assertEqual(self.session.opponent_hp, expected_hp)
                self.assertEqual((self.special.charge, self.special.uses, self.session.opponent_evades), (0, 1, 1))
                self.assertFalse(self.special.active)
                self.assertFalse(self.animation.special_active)
                self.assertFalse(self.animation.pending_impacts)
                self.assertFalse(self.animation.particles)
                self.assertEqual(self.animation.special_impact_strength(16), 0)
                for side in ("left", "right"):
                    pose = self.animation.player_punch(side, SimpleNamespace(state="EXTENDED", kind="hook"), 16)
                    self.assertFalse(pose.active)

    def test_evade_at_contact_cancels_damage_and_pending_impact(self):
        self.tick(10)
        self.tick(10.3)
        launch = 10.3 + SPECIAL_INTRO_SECONDS + .01
        self.tick(launch)
        timing = SPECIAL_TIMINGS["uppercut"]
        contact = launch + timing.load + timing.strike
        move = EvadeWindow(contact - EVADE_TELL, -1)
        self.opponent.windows.append(move)
        self.assertTrue(self.tick(move.starts_at))
        self.assertEqual(self.session.opponent_hp, 100)
        self.assertEqual(self.session.total, 0)
        self.assertFalse(self.animation.pending_impacts)
        self.assertIsNone(self.animation.special_impact_at)

    def test_tell_does_not_interrupt_until_the_actual_dodge_begins(self):
        self.tick(10)
        self.tick(10.3)
        self.opponent.consider(10.4, 12, 3, False)
        move = self.opponent.windows[-1]
        self.assertEqual(self.opponent.phase(10.4), "tell")
        self.assertFalse(self.tick(10.4))
        self.assertTrue(self.special.active)
        self.assertTrue(self.tick(move.starts_at))

    def test_skipped_evade_window_still_cancels_before_an_overdue_contact(self):
        self.tick(10)
        self.tick(10.3)
        self.tick(11.16)
        self.opponent.windows.append(EvadeWindow(11.2, -1))
        self.assertFalse(self.opponent.dodges_at(12))
        self.assertTrue(self.tick(12))
        self.assertEqual(self.session.opponent_hp, 100)

    def test_a_dodge_that_ended_before_activation_does_not_cancel_new_combo(self):
        move = EvadeWindow(9, -1)
        self.opponent.windows.append(move)
        self.assertFalse(self.opponent.dodges_between(move.ends_at, 10.3))
        self.tick(10)
        self.tick(10.3)
        for index in range(1, 301):
            self.assertFalse(self.tick(10.3 + index / 60))
        self.assertEqual(self.session.opponent_hp, 75)
        self.assertEqual(self.session.opponent_evades, 0)

    def test_canceled_capture_cannot_hit_later_but_new_normal_punch_can(self):
        self.tick(10)
        self.tick(10.3)
        self.opponent.windows.append(EvadeWindow(10.4, -1))
        self.assertTrue(self.tick(10.7))
        self.assertFalse(self.session.consume(PunchEvent("left", "extended", 10.5, 1, "uppercut")))
        self.assertTrue(self.session.consume(PunchEvent("left", "extended", 12, 2, "straight")))
        self.assertEqual(self.session.opponent_hp, 95)


if __name__ == "__main__":
    unittest.main()
