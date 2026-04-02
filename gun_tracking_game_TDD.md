**Gun Tracking Game**	Technical Design Document  v2.0
|<p>**GUN TRACKING GAME**</p><p>Technical Design Document</p><p>Version 2.0  —  Real-Time CV + Hand Tracking + Audio Detection</p>|
| :-: |

# **1.  Project Overview**
The Gun Tracking Game is a real-time, webcam-based shooting game where a physical toy gun becomes the game controller. The laptop camera tracks a bright pink marker on the gun muzzle, overlaying a crosshair on-screen that mirrors the gun's position. Players aim and shoot at targets by covering the marker or making a loud sound, with no additional hardware required.

|<p>**Core Concept**</p><p>Camera sees pink ring on toy gun → Computer detects it → Maps position to screen crosshair → Move gun = move crosshair. Cover the ring = FIRE. Uncover = RELOAD. Simple, physical, fun.</p>|
| :- |

# **2.  System Requirements & Technical Stack**
## **2.1  Runtime Requirements**

|**Component**|**Specification**|
| :- | :- |
|**Python Version**|3\.10+ (3.12 recommended)|
|**Operating System**|macOS, Linux, or Windows 10+|
|**Webcam**|Any built-in or USB camera, min 480p @ 30fps|
|**Microphone**|Built-in laptop mic is sufficient|
|**RAM**|4GB minimum (8GB recommended for smooth rendering)|
|**Display**|1280x720 minimum game resolution|

## **2.2  Python Libraries**

|**Library**|**Install**|**Purpose**|
| :- | :- | :- |
|opencv-python|pip install opencv-python|Camera capture, HSV color detection, morphological ops|
|mediapipe|pip install mediapipe|Google hand landmark tracking (21 points per hand)|
|numpy|pip install numpy|Array math, HSV masking, offset calculations|
|pygame-ce|pip install pygame-ce|Game window, rendering, event loop, HUD|
|sounddevice|pip install sounddevice|Background microphone monitoring for audio fire|
|scipy|pip install scipy|Signal smoothing / optional Kalman filter|

# **3.  System Architecture**
## **3.1  High-Level Data Flow**
Every frame follows a strict linear pipeline. Data flows in one direction only — no module calls back up the chain:

|<p>**FRAME PIPELINE (runs every ~33ms at 30 FPS)**</p><p></p><p>1\. camera.py        →  raw BGR frame (640x480, flipped)</p><p>2\. detection.py     →  pink\_pos (cx,cy,found) + hand\_pos (hx,hy,found)</p><p>3\. hand\_predictor   →  best\_pos (real or predicted coordinates)</p><p>4\. smoother.py      →  smooth\_pos (EMA-filtered, jitter removed)</p><p>5\. mapping.py       →  screen\_pos (mapped to 1280x720 game space)</p><p>6\. audio\_detector   →  bang\_detected (bool, from background thread)</p><p>7\. events.py        →  game\_event (SHOT | RELOAD | None)</p><p>8\. game/engine.py   →  updated game state (score, hits, ammo)</p><p>9\. game/render.py   →  frame drawn to pygame display</p>|
| :- |

## **3.2  File Structure**

|**File**|**Responsibility**|
| :- | :- |
|main.py|Entry point. Wires all modules, runs the main loop|
|camera.py|OpenCV webcam capture, frame flip, resize|
|detection.py|HSV pink detection + MediaPipe hand detection|
|hand\_predictor.py|Offset learning + prediction when pink ring lost|
|smoother.py|EMA smoothing to remove coordinate jitter|
|mapping.py|Camera pixel space → game screen space transform|
|audio\_detector.py|Background mic thread, RMS threshold firing|
|events.py|READY/FIRED state machine with debounce|
|game/engine.py|Game state: score, ammo, spawn logic, collision|
|game/target.py|Target + Particle dataclasses|
|game/render.py|All pygame draw calls: HUD, crosshair, effects|
|utils/config.py|All tuneable constants (HSV, audio, FPS, colors)|

# **4.  Module Deep-Dives**

|**Phase 1**|**Pink Marker Detection  —  detection.py**|**Core**|
| :-: | :- | :-: |

### **4.1  What It Does**
Isolates the bright magenta/pink ring on the toy gun muzzle from the webcam frame. Returns the (cx, cy) centroid of the ring and a boolean indicating whether it was found this frame.
### **4.2  How It Works**
1. Convert the BGR frame from OpenCV to HSV colour space (Hue-Saturation-Value). HSV makes colour-based filtering far more robust to lighting changes than RGB.
1. Apply cv2.inRange() with the pink HSV bounds to produce a binary mask (white = pink, black = everything else).
1. Run morphological Erode × 2 then Dilate × 2 with a 7×7 ellipse kernel. This removes noise (small pink blobs) and fills small gaps in the ring border.
1. Run cv2.findContours() and filter by minimum area (400 px²). This excludes the thin pink lanyard/wire while keeping the ring.
1. Select the largest surviving contour. Compute moments to find the centroid (cx, cy). Return (cx, cy, True).
1. If no contours pass the filter, return (0, 0, False).

|<p>**HSV Tuning Values**</p><p>Lower: H=140, S=100, V=80  |  Upper: H=175, S=255, V=255 The ring is vivid magenta (not pastel). White/grey walls = low false-positive risk. Ring is hollow — we detect the border, not a fill, which is fine.</p>|
| :- |

|**Phase 2**|**Hand Landmark Tracking  —  detection.py (MediaPipe)**|**Core**|
| :-: | :- | :-: |

### **4.3  Why Add Hand Tracking?**
The pink ring can be occluded when the gun tilts sharply, swings fast, or moves to the frame edge. Without a fallback, the crosshair would snap to the last-known position or the corner, breaking immersion. Hand tracking acts as a secondary sensor that's almost always visible even when the ring is not.
### **4.4  MediaPipe Hands Integration**
Google's MediaPipe Hands model returns 21 3D landmarks per hand in real-time. We only need the wrist landmark (index 0) as a stable anchor point near the gun grip.

- Initialize mp.solutions.hands with max\_num\_hands=1 and min\_detection\_confidence=0.7.
- On each frame, pass the RGB-converted frame to hands.process().
- If landmarks found, extract landmark[0] (wrist). Convert normalised coords (0.0–1.0) back to pixel space: hx = int(lm.x \* W), hy = int(lm.y \* H).
- Return (hx, hy, True) or (0, 0, False).

|<p>**Why Wrist (landmark 0)?**</p><p>The wrist is the most stable point on the hand — it moves the least relative to the gun body. The fingertips (landmarks 4, 8, 12) jitter significantly with grip changes. Wrist gives the best proxy for the gun's true position.</p>|
| :- |

|**Phase 3**|**Predictive Tracking  —  hand\_predictor.py**|**Build**|
| :-: | :- | :-: |

### **4.5  The Prediction Problem**
When the pink ring disappears from view (rapid movement, tilt, going out of frame), we need to keep the crosshair moving intelligently rather than freezing. The hand predictor uses the spatial relationship between the hand and the ring to estimate where the ring would be.
### **4.6  Offset Learning Phase**
Whenever BOTH the pink ring AND the hand are visible simultaneously, the system continuously records the offset vector between them:

offset\_dx = pink\_cx - hand\_hx

offset\_dy = pink\_cy - hand\_hy

These offsets are stored in a circular buffer of the last 30 frames. The running average of this buffer is the Learned Offset. This updates constantly so it adapts to different grip styles and gun orientations.
### **4.7  Prediction Phase (Ring Lost, Hand Visible)**
predicted\_x = hand\_hx + avg\_offset\_dx

predicted\_y = hand\_hy + avg\_offset\_dy

The velocity from the last few frames is also tracked. If the gun was moving fast, the prediction adds a decayed velocity component to extrapolate forward:

predicted\_x += velocity\_x \* 0.7   # 0.7 = decay factor
### **4.8  Extrapolation Phase (Both Lost)**
If both pink ring and hand disappear (e.g., gun swung fully out of frame), the predictor extrapolates using the last known velocity with an 0.85x decay rate per frame, for up to 20 frames before freezing. This keeps the crosshair smoothly gliding rather than jumping.

|**Phase 4**|**Coordinate Smoothing  —  smoother.py**|**Build**|
| :-: | :- | :-: |

### **4.9  Why Smoothing Is Required**
Raw centroids from contour detection jitter frame-to-frame by 5–15 pixels due to minor lighting changes, sub-pixel contour fitting, and JPEG compression artefacts. This makes the crosshair vibrate visually. An Exponential Moving Average (EMA) filters this jitter while preserving responsive movement.
### **4.10  EMA Formula**
smooth\_x = alpha \* raw\_x + (1 - alpha) \* prev\_smooth\_x

smooth\_y = alpha \* raw\_y + (1 - alpha) \* prev\_smooth\_y

Alpha = 0.25 by default. Higher alpha = more responsive but jitterier. Lower = smoother but laggy. This value is tunable in config.py.
### **4.11  Loss Handling**
If detection returns False (no ring or hand found), the smoother does NOT reset to (0, 0). Instead, it holds the last smoothed position. This prevents the crosshair from teleporting to a corner during momentary occlusion.

|**Phase 5**|**Coordinate Mapping  —  mapping.py**|**Build**|
| :-: | :- | :-: |

### **4.12  Camera vs Screen Space**
The webcam produces 640×480 pixel frames. The game renders at 1280×720. A direct linear scale maps camera coordinates to screen coordinates:

screen\_x = int((camera\_x / 640) \* 1280)

screen\_y = int((camera\_y / 480) \* 720)

Since the webcam is at the top of the screen looking down at a slight angle, a simple linear map works well for most positions. For pixel-perfect aiming, a calibration step (described in Phase 7) can replace this with a perspective homography transform.

|<p>**Important**</p><p>The frame is flipped horizontally (mirror mode) before detection. This means moving the gun right moves the crosshair right — natural and intuitive. No additional flip is needed in mapping.</p>|
| :- |

|**Phase 6**|**Event Detection  —  events.py**|**Build**|
| :-: | :- | :-: |

### **4.13  State Machine**
The gun has exactly two states: READY and FIRED. Transitions are triggered by detection events and audio events.

|**Current State**|**Trigger**|**Next State**|**Game Event**|
| :- | :- | :- | :- |
|READY|Ring disappears (6+ frames)|FIRED|**Emit SHOT**|
|READY|Audio bang detected|FIRED|**Emit SHOT**|
|FIRED|Ring reappears (2+ frames)|READY|**Emit RELOAD**|

### **4.14  Debounce Logic**
- SHOT requires 6 consecutive frames of ring-not-found. This prevents false fires from tracking blinks, rapid movement, or minor occlusion.
- RELOAD requires only 2 consecutive frames of ring-found. This feels snappy and natural.
- After a SHOT event, a 400ms cooldown prevents the audio detector from firing again immediately.

|**Phase 7**|**Audio Fire Detection  —  audio\_detector.py**|**Build**|
| :-: | :- | :-: |

### **4.15  Background Thread**
The audio detector runs on a separate Python thread so it never blocks the main game loop. It uses sounddevice to open a continuous microphone input stream.
### **4.16  Detection Algorithm**
1. Sample microphone at 44,100 Hz (standard audio).
1. Process audio in 1,024-sample blocks (~23ms each).
1. Compute RMS (Root Mean Square) amplitude of each block.
1. If RMS > threshold (default 0.25), set bang\_detected = True.
1. Start 400ms cooldown timer to ignore subsequent samples.
1. Main loop reads bang\_detected flag on each frame.

|<p>**Threshold Tuning**</p><p>0\.25 works well for typical laptop mics in a quiet room. If you're in a noisy environment, raise to 0.4. If the gun's cap sound is soft, lower to 0.15. This is exposed in config.py.</p>|
| :- |

|**Phase 8**|**Game Engine  —  game/engine.py**|**Build**|
| :-: | :- | :-: |

### **4.17  Game State**
The engine maintains a single GameState dataclass that acts as the ground truth for everything rendered and updated each frame:

- score  —  running total, displayed in HUD
- ammo  —  starts at 6, decrements on SHOT, resets on RELOAD
- targets  —  list of active Target objects
- particles  —  list of active Particle objects (hit effects)
- gun\_state  —  "READY" or "FIRED" (affects crosshair colour)
- is\_running  —  main loop flag
- time\_remaining  —  countdown timer (configurable, default 60s)
### **4.18  Target Spawning**
- A new target spawns every 1.5 seconds (configurable).
- Maximum 5 targets alive simultaneously.
- Position is random, padded 60px from screen edges.
- Radius is random between 30px (hard, more points) and 70px (easy, fewer points).
- Each target has a lifetime of 3.0 seconds before it expires.
### **4.19  Hit Detection**
On a SHOT event, the engine checks if the current screen cursor position is within the radius of any alive target:

dist = sqrt((cursor\_x - target.x)² + (cursor\_y - target.y)²)

if dist <= target.radius: → HIT

The first hit target is registered. Multiple simultaneous hits are not possible (one shot, one target). A particle burst is spawned at the target position.
### **4.20  Scoring**
- Hit a large target (radius ~70px): +10 points
- Hit a small target (radius ~30px): +25 points (scaled inversely to radius)
- Target expires without being hit: -5 points
- Missing shot (fire but hit nothing): +0 (no penalty)

|**Phase 9**|**Rendering System  —  game/render.py**|**Build**|
| :-: | :- | :-: |

### **4.21  Render Layers (drawn in order)**
1. Background — solid dark colour or optional live webcam feed composited in.
1. Targets — pulsing red circles with white outline. Pulse frequency increases as lifetime expires (urgency signal).
1. Particles — small circles expanding outward with basic physics (gravity + drag), fading out over 20 frames.
1. Floating score pop-ups — "+10" or "+25" text that rises and fades over 30 frames.
1. Crosshair — drawn last so it is always on top. Green in READY state, red in FIRED state. Consists of two intersecting lines plus a centre dot.
1. HUD — Score top-left, ammo icons top-right (filled circles = loaded, X = spent), timer countdown top-centre.
1. Event flash — "FIRE!" text briefly overlaid in bright yellow on SHOT, fading over 20 frames.

# **5.  Calibration System (Optional but Recommended)**
Because the webcam sits at the top-centre of the screen and looks forward (not straight down), there is a perspective mismatch: the gun at the bottom of your field of view corresponds to the bottom of the screen, but the exact mapping is not perfectly linear. The calibration step corrects for this.
### **5.1  Homography Calibration Procedure**
1. At game launch, optionally display a calibration screen with 4 target dots at the screen corners (or a 3×3 grid for higher accuracy).
1. Player points gun at each dot and pulls trigger to register the camera coordinate for that screen position.
1. System collects pairs: (camera\_x, camera\_y) ⇔ (screen\_x, screen\_y)
1. cv2.findHomography() computes the 3×3 perspective transform matrix M.
1. This matrix is stored and used in mapping.py on every frame instead of the simple linear scale.

|<p>**When to Use Calibration**</p><p>Without calibration: works fine for casual play, crosshair slightly drifts at edges. With calibration: pixel-accurate aiming, full competitive accuracy. Recommended for best experience. Calibration takes ~20 seconds and is saved to disk between sessions.</p>|
| :- |

# **6.  Configuration Reference  —  utils/config.py**

|**Constant**|**Default**|**Effect**|
| :- | :- | :- |
|HSV\_LOWER|(140,100,80)|Minimum pink hue-sat-val (tune per lighting)|
|HSV\_UPPER|(175,255,255)|Maximum pink hue-sat-val|
|MIN\_CONTOUR\_AREA|400|px² — filters out wire, dust, noise|
|SMOOTHING\_ALPHA|0\.25|EMA responsiveness (0.1=smooth, 0.5=snappy)|
|SHOT\_DEBOUNCE|6|Frames of loss required to fire|
|RELOAD\_DEBOUNCE|2|Frames of detection required to reload|
|AUDIO\_THRESHOLD|0\.25|RMS amplitude trigger (raise in noisy rooms)|
|AUDIO\_COOLDOWN\_MS|400|Cooldown after audio shot (prevent double-fire)|
|SPAWN\_INTERVAL|1\.5|Seconds between new target spawns|
|MAX\_TARGETS|5|Max simultaneous targets on screen|
|TARGET\_LIFETIME|3\.0|Seconds before a target auto-expires|
|MIN\_RADIUS|30|Smallest target radius (hardest)|
|MAX\_RADIUS|70|Largest target radius (easiest)|
|TARGET\_FPS|30|Game loop frame rate|
|SCREEN\_WIDTH|1280|Game resolution width|
|SCREEN\_HEIGHT|720|Game resolution height|

# **7.  Build Order & Test Gates**
Each phase must pass its test gate before the next phase begins. This ensures bugs are caught at the smallest possible scope.

|**#**|**Phase**|**Test Gate**|
| :- | :- | :- |
|**1**|**utils/config.py + detection.py**|pink\_tracker.py shows correct bounding box on all 6 gun angles|
|**2**|**detection.py + MediaPipe hands**|Console prints both pink pos and hand pos simultaneously|
|**3**|**hand\_predictor.py**|Cover ring with hand — crosshair prediction stays near gun, doesn’t teleport|
|**4**|**smoother.py**|Console coords lag slightly when moving fast but never snap|
|**5**|**mapping.py**|Point gun at each screen corner — mapped coords approx match corners|
|**6**|**audio\_detector.py**|Clap near mic — terminal prints BANG DETECTED reliably, no false positives|
|**7**|**events.py**|Cover/uncover ring repeatedly — prints SHOT/RELOAD reliably|
|**8**|**game/engine.py + render.py**|Window opens, crosshair tracks ring, changes colour on cover|
|**9**|**game/target.py**|Targets spawn, hit detection fires, score increments correctly|
|**10**|**main.py integration**|End-to-end: aim, move, shoot, hit targets, score updates|

# **8.  Risk Register & Mitigations**

|**Risk**|**Severity**|**Mitigation**|
| :- | :- | :- |
|Pink wire also detected|**Low**|Largest contour = ring (wire is thinner). Both same hue.|
|Ring occluded / tilted|**Medium**|HandPredictor fills in with wrist offset prediction|
|Lighting change|**Medium**|Widen S lower bound to 80; test at different times of day|
|False shots from blinks|**Low**|6-frame debounce. Momentary 1-2 frame losses ignored.|
|Cursor teleport on loss|**Low**|EMATracker holds last known position, never resets to (0,0)|
|Audio false positives|**Medium**|400ms cooldown + threshold tuning. Visual shot is default.|
|Frame drop < 15 FPS|**Medium**|Resize to 320×240 for detection only; render at full res|
|Perspective distortion at edges|**Medium**|Use homography calibration for pixel-accurate mapping|
|Hand not detected (dark skin / lighting)|**Medium**|Fallback to velocity extrapolation; improve confidence threshold|

# **9.  Setup & Installation**
## **9.1  Environment Setup**
\# Create virtual environment

python3 -m venv .venv

source .venv/bin/activate          # macOS / Linux

.venv\Scripts\activate              # Windows

\# Install all dependencies

pip install opencv-python mediapipe numpy pygame-ce sounddevice scipy

## **9.2  Running the Game**
python3 main.py

## **9.3  Controls**

|**Input**|**Action**|
| :- | :- |
|Aim gun at screen|Crosshair follows pink ring|
|Cover pink ring (6 frames)|FIRE — shoots at current crosshair position|
|Uncover pink ring|RELOAD — ammo restored|
|Loud bang / clap near mic|Alternative FIRE trigger|
|SPACE|Start game / restart after game over|
|Q or ESC|Quit the game|
|C (at start screen)|Run calibration procedure|

# **10.  Future Enhancements**
### **Gameplay**
- Moving targets that drift across the screen
- Multiple enemy types with different point values and speeds
- Boss targets requiring multiple shots
- Time-attack mode with decreasing spawn interval
### **Technical**
- Kalman filter replacing EMA for more accurate velocity-aware smoothing
- 3x3 calibration grid for higher mapping precision
- Save/load high scores to disk
- Webcam composited as live background behind targets
### **Polish**
- Sound effects: gunshot crack, reload click, target pop, game over jingle
- Animated start screen with animated crosshair preview
- Difficulty levels: Easy (slow spawns, large targets) / Hard (fast spawns, small targets)
- Particle system upgrade: sparks, smoke puffs, screen flash on miss

**END OF DOCUMENT**
Confidential — For Development Use Only	Page 
