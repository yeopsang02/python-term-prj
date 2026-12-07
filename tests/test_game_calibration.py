"""게임의 보정 키, 경기 시작 차단, 개인 기준 저장·재적용을 검사한다."""

from dataclasses import replace
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import play_sandbag as game
from punch_calibration import CURVE_KEYS, load_profiles
from punch_detector import ArmObservation


def arguments():
    return SimpleNamespace(camera=0, backend="auto", fist_threshold=.5, diagnostics=False,
                           self_test=False, demo=False, no_mirror=False, mute=True, duration=None)


class GameCalibrationTests(unittest.TestCase):
    def run_frame(self, keys, *, active=False, started=False):
        args = arguments()
        worker = game.tracking.PunchWorker(b"pose", b"hand", args, enable_curve_calibration=True)
        worker.start = Mock()  # 카메라와 모델은 실행하지 않는다.
        worker.summary = Mock(return_value={})
        for arm in worker.detector.arms.values():
            arm.extension_reference = ArmObservation(160, .9, .5, .3, .95)
        now = time.perf_counter()
        frame = game.tracking.ExperimentFrame(
            None, (), {}, worker.detector.snapshot(), now, 0, 30, 1,
            dodge=replace(worker.dodge_detector.snapshot(), tracked=True, calibration=1),
            guard=game.GuardStatus(now, True), calibration_active=active)
        worker.snapshot = Mock(return_value=(frame, ""))
        match = game.MatchRound()
        if started:
            match.start(now)
        events = [game.pygame.event.Event(game.pygame.KEYDOWN, key=key) for key in keys]
        events.append(game.pygame.event.Event(game.pygame.QUIT))
        with (patch.dict(os.environ, {"SDL_VIDEODRIVER": "dummy"}),
              patch.object(game.base, "model_bytes", return_value=b"pose"),
              patch.object(game.tracking, "gesture_model_bytes", return_value=b"hand"),
              patch.object(game.tracking, "PunchWorker", return_value=worker) as factory,
              patch.object(game, "MatchRound", return_value=match),
              patch.object(game, "BackgroundMusic"),
              patch.object(game.pygame.event, "get", return_value=events),
              patch.object(game, "render"), patch("builtins.print")):
            self.assertEqual(game.run(args), 0)
        self.assertTrue(factory.call_args.kwargs["enable_curve_calibration"])
        return worker, match, now

    def test_all_four_keys_and_keypad_keys_queue_calibration_before_start(self):
        for key, expected in game.tracking.CURVE_KEY_BINDINGS.items():
            with self.subTest(key=key):
                worker, match, captured_at = self.run_frame([key, game.pygame.K_SPACE])
                side, kind, requested_at = worker.curve_requests.get_nowait()
                self.assertEqual((side, kind), expected)
                self.assertGreaterEqual(requested_at, captured_at)
                self.assertFalse(match.started)  # 이전 프레임이 준비 완료여도 기다린다.

    def test_active_capture_blocks_start_and_idle_frame_allows_start(self):
        for active in (True, False):
            with self.subTest(active=active):
                _, match, _ = self.run_frame([game.pygame.K_SPACE], active=active)
                self.assertEqual(match.started, not active)

    def test_calibration_keys_are_ignored_during_a_match(self):
        worker, match, _ = self.run_frame(list(game.tracking.CURVE_KEY_BINDINGS), started=True)
        self.assertTrue(match.started)
        self.assertTrue(worker.curve_requests.empty())


class WorkerCalibrationPersistenceTests(unittest.TestCase):
    def test_all_four_calibrations_are_saved_applied_and_reloaded(self):
        with TemporaryDirectory() as directory, patch("builtins.print"):
            path = Path(directory) / "punch_profile.json"
            worker = game.tracking.PunchWorker(b"pose", b"hand", arguments(), profile_path=path,
                                               enable_curve_calibration=True)
            completed = set()
            for index, (side, kind) in enumerate(CURVE_KEYS):
                sign = 1 if side == "left" else -1
                guard = ArmObservation(92, .70, .3, .20, .95, hand_extent=.3,
                                       wrist_x=.45 * sign, wrist_y=-.45)
                arm = worker.detector.arms[side]
                arm.state, arm.baseline = "READY", guard
                endpoint = replace(guard, angle=156 if kind == "hook" else 97,
                                   wrist_x=-.05 * sign, wrist_y=-.45 if kind == "hook" else -.56)
                motion = (endpoint,) if kind == "hook" else (replace(guard, wrist_y=-.31), endpoint)
                for repetition in range(3):
                    start = index * 30 + repetition * 8
                    worker.curve_requests.put((side, kind, start))
                    for number, observation in enumerate((guard, *motion, guard)):
                        worker.update_curve_calibration(start + 1.05 + number * .1, {side: observation})
                    if repetition < 2:
                        self.assertEqual(set(load_profiles(path)), completed)
                completed.add((side, kind))
                self.assertEqual(set(load_profiles(path)), completed)
                self.assertEqual(arm.motion.profiles[kind], load_profiles(path)[side, kind])
            reloaded = game.tracking.PunchWorker(b"pose", b"hand", arguments(), profile_path=path)
            self.assertEqual(reloaded.profiles, worker.profiles)
            for (side, kind), profile in worker.profiles.items():
                self.assertEqual(reloaded.detector.arms[side].motion.profiles[kind], profile)


if __name__ == "__main__":
    unittest.main()
