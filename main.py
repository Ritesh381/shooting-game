"""
Gun Tracking Game — Main Entry Point (Performance Optimised)
=============================================================
Pipeline per frame:
  Camera → Detector (smart-scheduled) → Predictor → Smoother → Mapper
       → Events → Engine → Renderer

KEY DESIGN: When a SHOT fires, we use the last-known-good AIM position
(where the crosshair was when the pink ring was last visible), NOT the
current degraded/extrapolated position. This solves the fundamental
issue where covering the ring (to fire) causes the crosshair to drift
away from the target the user was actually aiming at.

Usage:  python3 main.py
"""

import sys
import time
import pygame
from camera import Camera
from detection import Detector
from hand_predictor import HandPredictor
from smoother import Smoother
from mapping import CoordinateMapper
from audio_detector import AudioDetector
from events import EventMachine
from game.engine import GameEngine, PHASE_START, PHASE_PLAYING, PHASE_GAME_OVER
from game.render import Renderer


def main():
    print("=" * 50)
    print("  GUN TRACKING GAME")
    print("=" * 50)
    print()
    print("[main] Initialising modules...")

    camera = Camera()
    detector = Detector()
    predictor = HandPredictor()
    smoother = Smoother()
    mapper = CoordinateMapper()
    audio = AudioDetector()
    events = EventMachine()
    engine = GameEngine()
    renderer = Renderer()

    audio.start()

    print("[main] All modules ready.")
    print()
    print("  Controls:")
    print("    SPACE  — Start game / restart")
    print("    Q/ESC  — Quit")
    print()

    running = True

    # FPS tracking
    frame_times = []
    fps_print_interval = 60
    frame_counter = 0

    import collections
    
    # ── AIM POSITION TRACKING ──────────────────────────────────────
    # To compensate for "trigger pull / slide movement", the pink ring 
    # physically dips down just before it's covered. If we use the exact 
    # last frame, it shoots the ground! Instead, we buffer the last few 
    # frames and use the position from BEFORE the dip started.
    aim_buffer = collections.deque(maxlen=6)  # ~200ms of history
    stable_aim = None

    try:
        while running:
            frame_start = time.perf_counter()

            # ── 1. Pygame events ───────────────────────────────────
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key in (pygame.K_q, pygame.K_ESCAPE):
                        running = False
                    elif event.key == pygame.K_SPACE:
                        if engine.phase in (PHASE_START, PHASE_GAME_OVER):
                            engine.start_game()
                            events.reset()
                            predictor = HandPredictor()
                            smoother.reset()
                            aim_buffer.clear()
                            stable_aim = None

            if not running:
                break

            # ── 2. Capture ─────────────────────────────────────────
            frame = camera.read_frame()
            if frame is None:
                continue

            # ── 3. Detection (pink always, hand only when needed) ──
            detection_result = detector.detect(frame)

            pink_x = detection_result["pink_x"]
            pink_y = detection_result["pink_y"]
            pink_found = detection_result["pink_found"]
            hand_x = detection_result["hand_x"]
            hand_y = detection_result["hand_y"]
            hand_found = detection_result["hand_found"]

            # ── 4. Prediction ──────────────────────────────────────
            best_x, best_y, source = predictor.update(
                pink_x, pink_y, pink_found,
                hand_x, hand_y, hand_found,
            )

            # ── 5. Smoothing ───────────────────────────────────────
            if source == "frozen":
                smooth_x, smooth_y = smoother.hold()
            else:
                smooth_x, smooth_y = smoother.smooth(best_x, best_y)

            # ── 6. Mapping ─────────────────────────────────────────
            screen_x, screen_y = mapper.map(smooth_x, smooth_y)

            # ── 7. Update aim position ─────────────────────────────
            # Save the coordinate if pink is found. We use the oldest 
            # item in the small buffer as our "stable frame before flinch".
            if pink_found:
                aim_buffer.append((screen_x, screen_y))
                stable_aim = aim_buffer[0]  # Grab the oldest buffered position
            
            # If stable_aim is None (e.g. start of game), fallback to current
            if stable_aim is None:
                stable_aim = (screen_x, screen_y)

            # ── 8. Events ─────────────────────────────────────────
            bang = audio.bang_detected
            if bang:
                audio.reset()

            game_event = events.update(pink_found, bang)

            # ── 9. Engine ──────────────────────────────────────────
            # For display: use the live crosshair (screen_x, screen_y)
            # For hit detection: use the stable_aim (ignoring the gun dip)
            if game_event == "SHOT":
                frame_state = engine.update(stable_aim[0], stable_aim[1], game_event)
            else:
                frame_state = engine.update(screen_x, screen_y, game_event)

            # ── 10. Render ─────────────────────────────────────────
            renderer.render(frame_state, camera_frame=frame)

            # ── FPS tracking ───────────────────────────────────────
            frame_time = time.perf_counter() - frame_start
            frame_times.append(frame_time)
            frame_counter += 1

            if frame_counter % fps_print_interval == 0:
                avg_ms = (sum(frame_times) / len(frame_times)) * 1000
                fps = 1000.0 / avg_ms if avg_ms > 0 else 0
                print(f"  FPS: {fps:.0f}  |  frame: {avg_ms:.1f}ms  |  "
                      f"src: {source}  |  gun: {events.state}  |  "
                      f"aim: ({stable_aim[0]:.0f},{stable_aim[1]:.0f})  |  score: {engine.score}",
                      end="\r")
                frame_times.clear()

    except KeyboardInterrupt:
        print("\n[main] Interrupted")

    finally:
        print("\n[main] Shutting down...")
        audio.stop()
        detector.release()
        camera.release()
        renderer.cleanup()
        print("[main] Goodbye!")


if __name__ == "__main__":
    main()
