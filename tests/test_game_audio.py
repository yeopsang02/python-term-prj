"""경기 BGM의 반복 시작, 일시정지·복귀와 오디오 오류 처리를 검사한다."""

import unittest
from unittest.mock import patch

import pygame
from game_audio import BackgroundMusic


class MusicTests(unittest.TestCase):
    def setUp(self):
        self.patch = patch("game_audio.pygame.mixer")
        self.mixer = self.patch.start()
        self.addCleanup(self.patch.stop)
        self.mixer.get_init.return_value = (22050, -16, 1)

    def test_repeated_game_frames_start_the_loop_only_once(self):
        music = BackgroundMusic()
        music.sync(False)
        self.mixer.music.play.assert_not_called()
        for _ in range(60):
            music.sync(True)
        self.mixer.music.play.assert_called_once_with(loops=-1)

    def test_toggle_preserves_playback_position_instead_of_restarting(self):
        music = BackgroundMusic()
        music.sync(True)
        music.toggle()
        self.mixer.music.pause.assert_called_once()
        self.assertFalse(music.enabled)
        music.toggle()
        self.mixer.music.unpause.assert_called_once()
        self.mixer.music.play.assert_called_once()

    def test_restart_wait_and_game_over_pause_until_active_again(self):
        music = BackgroundMusic()
        music.sync(True)
        for _ in range(60):
            music.sync(False)
        self.mixer.music.pause.assert_called_once()
        music.sync(True)
        self.mixer.music.unpause.assert_called_once()

    def test_muted_launch_never_initializes_audio_or_loads_music(self):
        music = BackgroundMusic(disabled=True)
        music.toggle()
        music.sync(True)
        music.set_volume(.5)
        self.assertFalse(music.enabled)
        self.mixer.init.assert_not_called()
        self.mixer.music.load.assert_not_called()
        self.mixer.music.play.assert_not_called()

    def test_volume_is_limited_to_valid_range(self):
        music = BackgroundMusic()
        self.mixer.music.set_volume.assert_called_with(.25)
        music.set_volume(-1)
        self.mixer.music.set_volume.assert_called_with(0)
        music.set_volume(2)
        self.mixer.music.set_volume.assert_called_with(1)

    def test_missing_track_does_not_stop_the_game(self):
        self.mixer.music.load.side_effect = FileNotFoundError("test missing track")
        music = BackgroundMusic()
        music.sync(True)
        self.assertFalse(music.available)
        self.mixer.music.play.assert_not_called()

    def test_playback_device_error_does_not_repeat_on_every_frame(self):
        self.mixer.music.play.side_effect = pygame.error("test audio device failure")
        music = BackgroundMusic()
        music.sync(True)
        music.sync(True)
        self.assertFalse(music.available)
        self.mixer.music.play.assert_called_once()

    def test_shutdown_stops_music_and_releases_the_file(self):
        music = BackgroundMusic()
        music.sync(True)
        music.close()
        music.close()
        self.mixer.music.stop.assert_called_once()
        self.mixer.music.unload.assert_called_once()
        self.assertFalse(music.loaded)


if __name__ == "__main__":
    unittest.main()
