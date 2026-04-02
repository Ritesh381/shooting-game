# Gun Tracking Game Implementation Plan

Based on the Technical Design Document (v2.0), this plan outlines the step-by-step development process to build the real-time OpenCV + Hand Tracking game.

## Phase 1: Environment & Configuration ✅
**Objective**: Set up the project foundation and centralize constants.
- **Tasks**:
  - ✅ Initialize the virtual environment and install dependencies (`opencv-python`, `mediapipe`, `numpy`, `pygame-ce`, `sounddevice`, `scipy`).
  - ✅ Create the `utils/config.py` file to store all tuning values (HSV bounds, contour areas, debouncing frames, resolutions, audio thresholds).
  - ✅ Scaffold the basic project directory structure (`utils/`, `game/`, etc.).

## Phase 2: Pink Marker Detection (`detection.py`) ✅
**Objective**: Implement core computer vision to track the pink ring.
- **Tasks**:
  - ✅ Create `detection.py` and set up webcam capture (`camera.py`).
  - ✅ Implement BGR to HSV conversion.
  - ✅ Implement `cv2.inRange` using `config.py` thresholds.
  - ✅ Apply morphological operations (Erode, Dilate) to filter noise.
  - ✅ Extract contours and calculate the largest valid centroid `(cx, cy)`.
- **Test Gate**: ✅ 6/6 images detected. Video detection rates: 78% (normal), 74% (fast), 73% (shot-front), 100% (shot-side).

## Phase 3: Hand Landmark Fallback (`detection.py`) ✅
**Objective**: Integrate MediaPipe to track the wrist position as a secondary anchor.
- **Tasks**:
  - ✅ Initialize MediaPipe HandLandmarker (Tasks API v0.10.33+) in `detection.py`.
  - ✅ Process the frame to extract the wrist landmark (Landmark 0).
  - ✅ Convert the normalized coordinates to pixel space.
- **Test Gate**: ✅ Both pink pos and hand pos detected simultaneously. Hand detection: 62% (movement), 54% (shot-front).

## Phase 4: Predictor & Smoother (`hand_predictor.py`, `smoother.py`) ✅
**Objective**: Guarantee a smooth, uninterrupted crosshair even when the marker is occluded.
- **Tasks**:
  - ✅ **Predictor**: 3-tier fallback (pink→wrist offset→velocity extrapolation) with circular buffer offset learning.
  - ✅ **Smoother**: EMA filter (α=0.25) with hold-on-loss behavior. Never resets to (0,0).
- **Test Gate**: ✅ Offset learning works (dx=20, dy=-20). Tier 2 prediction and Tier 3 extrapolation validated. Smoother holds position on loss.

## Phase 5: Space Mapping & Calibration (`mapping.py`) ✅
**Objective**: Map the raw camera space (e.g., 640x480) onto the high-resolution game canvas (1280x720).
- **Tasks**:
  - ✅ Implement linear scaling (640×480 → 1280×720).
  - ✅ X-axis mirroring handled in camera.py (frame flip).
  - ✅ Homography calibration support with `cv2.findHomography` + save/load.
- **Test Gate**: ✅ (0,0)→(0,0), (320,240)→(640,360), (640,480)→(1279,719).

## Phase 6: Event Drivers (`audio_detector.py`, `events.py`) ✅
**Objective**: Define the `READY` and `FIRED` states based on CV triggers and audio inputs.
- **Tasks**:
  - ✅ **Audio Engine**: Background thread with `sounddevice`, RMS threshold (0.25), 400ms cooldown.
  - ✅ **Event Machine**: 6-frame debounce for SHOT, 2-frame debounce for RELOAD, audio bang integration.
- **Test Gate**: ✅ 6 lost frames → SHOT, 2 found frames → RELOAD. State machine transitions correct.

## Phase 7: Game Engine Mechanics (`game/engine.py`, `game/target.py`) ✅
**Objective**: Assemble the internal core game state, target lifecycles, and physics.
- **Tasks**:
  - ✅ Dataclasses: `Target` (pulsing urgency), `Particle` (physics+fade), `FloatingText` (rise+fade).
  - ✅ `GameEngine` with 3 phases (START/PLAYING/GAME_OVER), score, ammo, timer.
  - ✅ Random spawner (1.5s interval, max 5, radius 30-70px, edge padding 60px).
  - ✅ Hit detection: `sqrt((cx-tx)² + (cy-ty)²) <= radius`. Inverse-radius scoring (small=25, large=10).
- **Test Gate**: ✅ Engine starts, spawns targets, hit detection and scoring work correctly.

## Phase 8: Frontend & Rendering (`game/render.py`) ✅
**Objective**: Build visual layers and polish using `pygame-ce`.
- **Tasks**:
  - ✅ 7 render layers: Background (camera feed), Targets (glow+pulse), Particles (fade), Score pops, Crosshair (green/red), HUD (score/ammo/timer), Fire flash.
  - ✅ Start screen with animated crosshair. Game over screen with accuracy stats.
- **Test Gate**: ✅ All imports clean. Renderer initialises correctly.

## Phase 9: System Integration (`main.py`) ✅
**Objective**: Wire all separated modules executing at a stable 30 FPS.
- **Tasks**:
  - ✅ Master frame loop with full pipeline: Camera → Detector → Predictor → Smoother → Mapper → Events → Engine → Renderer.
  - ✅ Keyboard handling (SPACE=start, Q/ESC=quit), audio bang integration, clean shutdown.
- **Test Gate**: ✅ All 11 modules import and wire together. Ready for end-to-end play test.
