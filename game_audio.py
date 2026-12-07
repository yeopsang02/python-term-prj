"""경기 상태에 따라 스트리밍 배경음악을 재생한다. 펀치 효과음과 채널을 분리한다."""

from pathlib import Path
from array import array
import math
import random
import sys

import pygame


MUSIC_PATH = Path(__file__).resolve().parent / "assets" / "audio" / "kulakovka-boxing-283968.mp3"


def make_special_sounds(disabled=False):
    """외부 음원 없이 상승음과 저음·타격 잡음을 합성한다."""
    if disabled or not pygame.mixer.get_init():
        return None, None
    try:
        rate, _, channels = pygame.mixer.get_init()
        rng = random.Random(31)
        sounds = []
        for charge, duration in ((True, .65), (False, .36)):
            samples = array("h")
            for index in range(round(rate * duration)):
                t = index / rate
                if charge:
                    wave = math.sin(math.tau * (130 * t + 460 * t * t))
                    value = 7000 * math.sin(math.pi * t / duration) * (wave + .20 * rng.uniform(-1, 1))
                else:
                    low = math.sin(math.tau * (88 * t - 52 * t * t)) * math.exp(-12 * t)
                    crack = rng.uniform(-1, 1) * math.exp(-38 * t)
                    value = 15500 * (.72 * low + .6 * crack)
                sample = max(-32767, min(32767, round(value)))
                samples.extend([sample] * channels)
            sounds.append(pygame.mixer.Sound(buffer=samples))
        return tuple(sounds)
    except pygame.error:
        return None, None


class BackgroundMusic:
    def __init__(self, path=MUSIC_PATH, disabled=False, volume=.25):
        self.disabled = disabled
        self.enabled = not disabled
        self.volume = max(0.0, min(1.0, volume))
        self.active = self.available = self.playing = self.paused = self.loaded = False
        self.error = ""
        if disabled:
            return
        try:
            if not pygame.mixer.get_init():
                pygame.mixer.init(frequency=44100, size=-16, channels=2, buffer=512)
            pygame.mixer.music.load(str(path))
            self.loaded = self.available = True
            pygame.mixer.music.set_volume(self.volume)
        except (pygame.error, OSError) as error:
            self._fail(error)

    def _fail(self, error):
        self.available = False
        self.error = str(error)
        print(f"BGM_UNAVAILABLE: {error}", file=sys.stderr, flush=True)

    def sync(self, active):
        self.active = bool(active)
        if not self.available:
            return
        try:
            if self.active and self.enabled:
                if not self.playing:
                    pygame.mixer.music.play(loops=-1)
                    self.playing, self.paused = True, False
                elif self.paused:
                    pygame.mixer.music.unpause()
                    self.paused = False
            elif self.playing and not self.paused:
                pygame.mixer.music.pause()
                self.paused = True
        except (pygame.error, OSError) as error:
            self._fail(error)

    def toggle(self):
        if not self.disabled:
            self.enabled = not self.enabled
            self.sync(self.active)

    def set_volume(self, volume):
        self.volume = max(0.0, min(1.0, round(volume, 2)))
        if self.available:
            try:
                pygame.mixer.music.set_volume(self.volume)
            except (pygame.error, OSError) as error:
                self._fail(error)

    def close(self):
        if self.loaded:
            try:
                pygame.mixer.music.stop()
                pygame.mixer.music.unload()
            except pygame.error:
                pass
        self.loaded = self.available = self.playing = self.paused = False
