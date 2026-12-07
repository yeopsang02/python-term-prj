"""실제 게임 이벤트 큐의 머리 재보정이 상대 공격 예고를 지우지 않는다."""

from dataclasses import replace
import os
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import play_sandbag as game
from defense_practice import DefensePractice, DefenseSample, OpponentAttack
from boxing_scene import opponent_pose


class AttackTrackingResetTests(unittest.TestCase):
    def test_game_queue_head_reset_preserves_committed_attack_cue(self):
        args = SimpleNamespace(camera=0, backend="auto", fist_threshold=.5, diagnostics=False,
                               self_test=False, demo=False, no_mirror=False, mute=True, duration=None)
        worker = game.tracking.PunchWorker(b"pose", b"hand", args)
        worker.start = Mock()
        worker.summary = Mock(return_value={})
        now = time.perf_counter()
        frame = game.tracking.ExperimentFrame(
            None, (), {}, worker.detector.snapshot(), now, 0, 30, 1,
            dodge=replace(worker.dodge_detector.snapshot(), tracked=True, calibration=1),
            guard=game.GuardStatus(now, True))
        worker.snapshot = Mock(return_value=(frame, ""))
        worker.event_queue.put(("dodge_reset", None))
        match = game.MatchRound()
        match.start(now - 2.2)
        defense = DefensePractice((OpponentAttack("hook", "left"),))
        defense.start(now - 2.2)
        defense.observe(DefenseSample(now - .1, True, False))
        defense.update(now - .1)
        impact = defense.impact_at
        self.assertEqual(defense.phase, "WINDUP")
        with (patch.dict(os.environ, {"SDL_VIDEODRIVER": "dummy"}),
              patch.object(game.base, "model_bytes", return_value=b"pose"),
              patch.object(game.tracking, "gesture_model_bytes", return_value=b"hand"),
              patch.object(game.tracking, "PunchWorker", return_value=worker),
              patch.object(game, "MatchRound", return_value=match),
              patch.object(game, "DefensePractice", return_value=defense),
              patch.object(game, "BackgroundMusic"),
              patch.object(game.pygame.event, "get", return_value=[game.pygame.event.Event(game.pygame.QUIT)]),
              patch.object(game, "render") as render,
              patch("builtins.print")):
            self.assertEqual(game.run(args), 0)
        self.assertEqual((defense.phase, defense.impact_at, defense.attack), ("WINDUP", impact, 1))
        rendered_defense = render.call_args.args[14]
        self.assertIs(rendered_defense, defense)
        self.assertGreater(opponent_pose(defense, impact).extension, .99)

    def windup(self):
        defense = DefensePractice((OpponentAttack("hook", "left"),))
        defense.start(0)
        defense.observe(DefenseSample(2, True, False))
        defense.update(2)
        return defense

    def test_generic_tracking_cancellation_cannot_erase_a_committed_attack(self):
        defense = self.windup()
        impact = defense.impact_at
        for _ in range(3):
            self.assertFalse(defense.cancel())
            self.assertEqual((defense.phase, defense.impact_at, defense.attack), ("WINDUP", impact, 1))
        defense.observe(DefenseSample(impact, True, False, True, "right", True))
        result = defense.update(impact)
        self.assertEqual(result.outcome, "dodged")

    def test_head_recalibration_keeps_attack_but_does_not_reuse_precalibration_guard(self):
        defense = self.windup()
        impact = defense.impact_at
        defense.observe(DefenseSample(impact - .01, True, True))
        defense.reset_tracking()
        self.assertFalse(defense.samples)
        self.assertEqual(defense.impact_at, impact)
        result = defense.update(impact + defense.result_wait + .01)
        self.assertEqual((result.outcome, defense.hp, defense.blocks), ("untracked", 100, 0))
        self.assertEqual(opponent_pose(defense, impact + defense.result_wait + .01).extension, 1)

    def test_head_recalibration_does_not_clear_a_successful_punch_pass(self):
        defense = self.windup()
        impact = defense.impact_at
        defense.observe(DefenseSample(impact, True, False, True, "right", True))
        defense.update(impact)
        until = defense.result_until
        defense.reset_tracking()
        defense.update(impact + .1)
        self.assertEqual((defense.phase, defense.result_until), ("RESULT", until))
        self.assertEqual(opponent_pose(defense, impact + .1).extension, 1)

    def test_explicit_match_end_and_disabling_still_stop_attacks(self):
        for action in ("finish", "toggle"):
            with self.subTest(action=action):
                defense = self.windup()
                getattr(defense, action)()
                self.assertEqual((defense.phase, defense.impact_at), ("WAIT", None))


if __name__ == "__main__":
    unittest.main()
