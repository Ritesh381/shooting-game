"""
Gun Tracking Game — Central Configuration
==========================================
All tuneable constants live here. Every module imports from this file
so values can be adjusted in one place without hunting through code.

Organised by subsystem. Values sourced from TDD v2.0.
"""

import numpy as np

# ═══════════════════════════════════════════════════════════════════════
# CAMERA
# ═══════════════════════════════════════════════════════════════════════
CAMERA_INDEX = 0                    # Default webcam device index
CAMERA_WIDTH = 640                  # Capture resolution width
CAMERA_HEIGHT = 480                 # Capture resolution height
CAMERA_FPS = 30                     # Requested capture FPS

# ═══════════════════════════════════════════════════════════════════════
# HSV PINK MARKER DETECTION
# ═══════════════════════════════════════════════════════════════════════
# The pink ring on the toy gun muzzle is vivid magenta.
# These bounds work well against white/grey walls with indoor lighting.
# If detection flickers, widen S_LOWER toward 80 or V_LOWER toward 60.
HSV_LOWER = np.array([140, 100, 80])     # (H, S, V) minimum
HSV_UPPER = np.array([175, 255, 255])    # (H, S, V) maximum

# Morphological cleanup kernel
MORPH_KERNEL_SIZE = 5               # Ellipse kernel diameter (px) — smaller=faster
MORPH_ERODE_ITER = 1                # Erosion passes (1 is enough for noise)
MORPH_DILATE_ITER = 1               # Dilation passes (1 is enough to fill gaps)

# Contour filtering
MIN_CONTOUR_AREA = 300              # px² — reject the thin pink cord
                                    # Lowered from 400 to catch the ring
                                    # at more angles/distances.

# Detection frame downscale for speed — pink detection runs on a
# smaller frame to reduce HSV/morphology/contour cost.
DETECTION_SCALE = 0.5               # 0.5 = process at 320×240 (4x faster)

# ═══════════════════════════════════════════════════════════════════════
# MEDIAPIPE HAND TRACKING
# ═══════════════════════════════════════════════════════════════════════
MP_MAX_HANDS = 1                    # Only track the gun hand
MP_DETECTION_CONFIDENCE = 0.5       # Lowered for faster detection
MP_TRACKING_CONFIDENCE = 0.4        # Lowered — speed over precision
MP_MODEL_COMPLEXITY = 1             # 0=lite, 1=full (better accuracy)

# Hand detection is expensive (~30-50ms). Only run it when
# the pink ring is lost, not every frame.
HAND_DETECT_INTERVAL = 3            # Run hand detection every N frames
                                    # when pink IS found (offset learning)
HAND_DETECT_ON_LOSS = True          # Always run when pink is lost

# ═══════════════════════════════════════════════════════════════════════
# MEDIAPIPE POSE TRACKING  (enhanced body-movement prediction)
# ═══════════════════════════════════════════════════════════════════════
# Used when the hand is off-frame to infer gun direction from upper body.
POSE_ENABLED = True                 # Set False to disable pose fallback
POSE_DETECTION_CONFIDENCE = 0.5
POSE_TRACKING_CONFIDENCE = 0.5
POSE_MODEL_COMPLEXITY = 1           # 0=lite, 1=full, 2=heavy

# ═══════════════════════════════════════════════════════════════════════
# HAND PREDICTOR  (offset learning + fallback)
# ═══════════════════════════════════════════════════════════════════════
OFFSET_BUFFER_SIZE = 15             # Circular buffer length (frames)
                                    # Reduced from 30 — adapts faster
                                    # to grip changes.
VELOCITY_DECAY = 0.8                # Per-frame velocity damping when
                                    # predicting from wrist offset
EXTRAPOLATION_DECAY = 0.9           # Per-frame decay when BOTH signals
                                    # lost — higher = more momentum
MAX_EXTRAPOLATION_FRAMES = 30       # Extended from 20 — keep crosshair
                                    # gliding longer during fast sweeps

# ═══════════════════════════════════════════════════════════════════════
# COORDINATE SMOOTHER  (Exponential Moving Average)
# ═══════════════════════════════════════════════════════════════════════
SMOOTHING_ALPHA = 1.0               # 1.0 = raw (zero lag, completely disables smoothing).
                                    # This guarantees the cursor stays exactly 
                                    # with the gun no matter how fast it moves.

# ═══════════════════════════════════════════════════════════════════════
# COORDINATE MAPPING  (camera space → game screen space)
# ═══════════════════════════════════════════════════════════════════════
# Simple linear scaling. For pixel-perfect aim, use homography calibration.
USE_HOMOGRAPHY = False              # True = use calibrated transform
CALIBRATION_FILE = "calibration.npz"  # Saved homography matrix

# ═══════════════════════════════════════════════════════════════════════
# EVENT DETECTION  (state machine + debounce)
# ═══════════════════════════════════════════════════════════════════════
SHOT_DEBOUNCE_FRAMES = 3            # Consecutive lost frames → SHOT
                                    # Was 6 — too slow at lower FPS.
                                    # 3 frames ≈ 100ms at 30fps.
RELOAD_DEBOUNCE_FRAMES = 1          # Consecutive found frames → RELOAD
                                    # Instant reload feel.

# ═══════════════════════════════════════════════════════════════════════
# AUDIO DETECTION  (background mic thread)
# ═══════════════════════════════════════════════════════════════════════
AUDIO_SAMPLE_RATE = 44100           # Hz (standard audio)
AUDIO_BLOCK_SIZE = 1024             # Samples per block (~23ms)
AUDIO_THRESHOLD = 0.15              # RMS amplitude trigger — lowered for
                                    # better detection of cap gun sounds
AUDIO_COOLDOWN_MS = 300             # Reduced from 400 — faster re-fire

# ═══════════════════════════════════════════════════════════════════════
# GAME ENGINE
# ═══════════════════════════════════════════════════════════════════════
GAME_DURATION = 60                  # Seconds per round
STARTING_AMMO = 6                   # Bullets per magazine
SPAWN_INTERVAL = 1.5                # Seconds between new target spawns
MAX_TARGETS = 5                     # Max alive targets at once
TARGET_LIFETIME = 3.0               # Seconds before a target auto-expires
MIN_TARGET_RADIUS = 30              # Smallest target (hardest, most points)
MAX_TARGET_RADIUS = 70              # Largest target (easiest, fewer points)
TARGET_EDGE_PADDING = 60            # px from screen edge for spawn zone

# Scoring
SCORE_HIT_LARGE = 10               # Points for hitting radius ~70
SCORE_HIT_SMALL = 25               # Points for hitting radius ~30
SCORE_MISS_PENALTY = 0              # No penalty for missing
SCORE_EXPIRE_PENALTY = 0            # No penalty for letting target expire

# ═══════════════════════════════════════════════════════════════════════
# RENDERING  (pygame-ce)
# ═══════════════════════════════════════════════════════════════════════
SCREEN_WIDTH = 1280                 # Game window width
SCREEN_HEIGHT = 720                 # Game window height
TARGET_FPS = 30                     # Render/game-loop frame rate

# Colors (RGB tuples)
COLOR_BG = (15, 15, 25)             # Deep dark blue-black background
COLOR_CROSSHAIR_READY = (0, 255, 100)   # Green — gun is loaded
COLOR_CROSSHAIR_FIRED = (255, 50, 50)   # Red — just fired
COLOR_TARGET = (220, 40, 40)             # Target body red
COLOR_TARGET_OUTLINE = (255, 255, 255)   # Target stroke white
COLOR_HUD_TEXT = (255, 255, 255)         # HUD text white
COLOR_SCORE_POP = (255, 255, 80)         # Floating "+10" yellow
COLOR_FIRE_FLASH = (255, 255, 0)         # "FIRE!" flash yellow
COLOR_AMMO_LOADED = (0, 200, 255)        # Ammo dot — loaded (cyan)
COLOR_AMMO_SPENT = (80, 80, 80)          # Ammo dot — spent (grey)

# Particle / effect durations (frames)
PARTICLE_LIFETIME = 20              # Frames before particle fades out
SCORE_POP_LIFETIME = 30             # Frames for floating score text
FIRE_FLASH_LIFETIME = 20            # Frames for "FIRE!" overlay

# Crosshair geometry
CROSSHAIR_LENGTH = 20               # Half-length of crosshair lines (px)
CROSSHAIR_THICKNESS = 2             # Line width (px)
CROSSHAIR_DOT_RADIUS = 4            # Centre dot radius (px)

# ═══════════════════════════════════════════════════════════════════════
# DEBUG
# ═══════════════════════════════════════════════════════════════════════
DEBUG_SHOW_MASK = False             # Show HSV mask window
DEBUG_SHOW_HAND = False             # Draw hand landmarks on frame
DEBUG_SHOW_CONTOURS = False         # Draw detected contours on frame
DEBUG_PRINT_FPS = False             # Print FPS to console each frame
DEBUG_PRINT_COORDS = False          # Print raw/smooth coords to console
