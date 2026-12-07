"""Render synthetic game frames without opening a camera or playing audio."""

import argparse
from dataclasses import replace
import os
from pathlib import Path
import sys
import time

os.environ["SDL_VIDEODRIVER"] = "dummy"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pygame

import play_sandbag as game
from opponent_face import OpponentFace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "assets/local/graphics-preview.png")
    parser.add_argument("--state", choices=("guard", "attack", "hit", "weave", "special", "ko"), default="guard")
    args = parser.parse_args()
    pygame.display.init()
    pygame.font.init()
    pygame.display.set_mode(game.CANVAS_SIZE)
    fonts = game.base.fonts()
    fonts.append(pygame.font.Font(str(Path(os.environ["WINDIR"]) / "Fonts/malgun.ttf"), 48))
    screen = pygame.Surface(game.CANVAS_SIZE)
    session, animation = game.SandbagSession(), game.BoxingAnimation()
    animation.face = OpponentFace(ROOT / "assets/local/preview-default-face.png")
    keyboard = game.KeyboardInput(10)
    arms = keyboard.detector.snapshot()
    dodge = replace(keyboard.dodge_detector.snapshot(), tracked=True, calibration=1)
    guard = game.GuardStatus(12, True, True, True)
    defense, match = game.DefensePractice(), game.MatchRound()
    match.start(10)
    defense.start(10)
    defense.hp, session.opponent_hp = 85, 70
    session.special.charge = 2
    scene, preview, evasion = game.ArenaScene(), game.CameraPreview(), game.OpponentEvasion()
    now = 12.0
    if args.state == "attack":
        animation.hit("left", now - .25, "hook")
    elif args.state == "hit":
        animation.hit("right", now - .22, "straight")
        animation.show_impact("right", now - .07, "straight", False)
    elif args.state == "weave":
        dodge = replace(dodge, state="RIGHT", active=True, weaving=True, weave_origin="left")
        animation.evasion_pose(dodge, now - .25)
    elif args.state == "special":
        session.special.charge = 4
    elif args.state == "ko":
        animation.knockout.start(now - 1.4)
    timings = []
    for frame in range(9):
        start = time.perf_counter()
        game.render(screen, session, animation, now, fonts, arms, preview, None, True, False,
                    True, "", dodge, guard, defense, match, True, evasion, arena=scene)
        if frame:
            timings.append(time.perf_counter() - start)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pygame.image.save(screen, str(args.output))
    print(f"{args.output} | steady render {sum(timings) / len(timings) * 1000:.1f} ms (synthetic frame)")
    pygame.quit()


if __name__ == "__main__":
    main()
