"""
Detection Module — Performance Optimised
=========================================
Two detection systems with smart scheduling:
  1. HSV color detection     → runs every frame on downscaled image (fast)
  2. MediaPipe HandLandmarker → runs only when needed (expensive)

hand detection scheduling:
  - Pink FOUND: run hand detection every HAND_DETECT_INTERVAL frames
    (just for offset learning — not critical)
  - Pink LOST:  run hand detection every frame
    (critical for prediction fallback)

Data Flow:  camera.py → detection.py → hand_predictor.py
"""

import os
import cv2
import numpy as np
import mediapipe as mp
from utils.config import (
    HSV_LOWER,
    HSV_UPPER,
    MORPH_KERNEL_SIZE,
    MORPH_ERODE_ITER,
    MORPH_DILATE_ITER,
    MIN_CONTOUR_AREA,
    DETECTION_SCALE,
    MP_MAX_HANDS,
    MP_DETECTION_CONFIDENCE,
    MP_TRACKING_CONFIDENCE,
    HAND_DETECT_INTERVAL,
    HAND_DETECT_ON_LOSS,
    DEBUG_SHOW_CONTOURS,
    DEBUG_SHOW_HAND,
)

_MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
_HAND_MODEL_PATH = os.path.join(_MODEL_DIR, "hand_landmarker.task")


class PinkDetector:
    """
    HSV-based pink ring detector. Runs on a downscaled frame for speed,
    then scales coordinates back to full resolution.
    """

    def __init__(self):
        kernel_size = max(3, MORPH_KERNEL_SIZE)
        self.kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (kernel_size, kernel_size)
        )
        self._debug_mask = None
        self._scale = DETECTION_SCALE

        # Pre-compute the scaled minimum contour area
        self._min_area_scaled = MIN_CONTOUR_AREA * (self._scale ** 2)

    def detect(self, frame):
        """
        Detect pink ring centroid. Processes at DETECTION_SCALE for speed.

        Returns: (cx, cy, found) — coordinates are in FULL frame space.
        """
        h, w = frame.shape[:2]

        # Downscale for faster HSV/morph/contour processing
        if self._scale < 1.0:
            small = cv2.resize(frame, None, fx=self._scale, fy=self._scale,
                               interpolation=cv2.INTER_LINEAR)
        else:
            small = frame

        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, HSV_LOWER, HSV_UPPER)
        mask = cv2.erode(mask, self.kernel, iterations=MORPH_ERODE_ITER)
        mask = cv2.dilate(mask, self.kernel, iterations=MORPH_DILATE_ITER)
        self._debug_mask = mask

        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        valid = [c for c in contours if cv2.contourArea(c) >= self._min_area_scaled]

        if not valid:
            return 0, 0, False

        largest = max(valid, key=cv2.contourArea)
        M = cv2.moments(largest)
        if M["m00"] == 0:
            return 0, 0, False

        # Centroid in small-frame space → scale back to full
        cx = int((M["m10"] / M["m00"]) / self._scale)
        cy = int((M["m01"] / M["m00"]) / self._scale)
        return cx, cy, True

    def get_debug_mask(self):
        return self._debug_mask


class HandDetector:
    """
    MediaPipe HandLandmarker — only instantiated/called when needed.
    Uses IMAGE mode for simplicity.
    """

    def __init__(self):
        if not os.path.exists(_HAND_MODEL_PATH):
            raise FileNotFoundError(
                f"Hand model not found at {_HAND_MODEL_PATH}.\n"
                "Download: curl -sL -o models/hand_landmarker.task "
                "https://storage.googleapis.com/mediapipe-models/"
                "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
            )
        base_options = mp.tasks.BaseOptions(model_asset_path=_HAND_MODEL_PATH)
        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            num_hands=MP_MAX_HANDS,
            min_hand_detection_confidence=MP_DETECTION_CONFIDENCE,
            min_hand_presence_confidence=MP_DETECTION_CONFIDENCE,
            min_tracking_confidence=MP_TRACKING_CONFIDENCE,
        )
        self.landmarker = mp.tasks.vision.HandLandmarker.create_from_options(options)

    def detect(self, frame):
        """
        Returns: (hx, hy, found, landmarks)
        """
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self.landmarker.detect(mp_image)

        if not result.hand_landmarks or len(result.hand_landmarks) == 0:
            return 0, 0, False, None

        landmarks = result.hand_landmarks[0]
        wrist = landmarks[0]
        hx = int(wrist.x * w)
        hy = int(wrist.y * h)
        return hx, hy, True, landmarks

    def release(self):
        if hasattr(self, 'landmarker') and self.landmarker:
            self.landmarker.close()

    def __del__(self):
        self.release()


class Detector:
    """
    Unified detector with smart scheduling.

    Pink detection runs every frame (fast ~2ms on downscaled image).
    Hand detection is expensive (~30-50ms) and scheduled:
      - Every HAND_DETECT_INTERVAL frames when pink IS found
      - Every frame when pink is LOST (critical for prediction)
    """

    def __init__(self):
        self.pink = PinkDetector()
        self.hand = HandDetector()
        self._frame_count = 0
        self._last_hand_result = (0, 0, False, None)

    def detect(self, frame):
        """Run detection with smart hand-tracking scheduling."""
        self._frame_count += 1

        # Always run pink detection (fast — ~2ms on 320×240)
        pink_x, pink_y, pink_found = self.pink.detect(frame)

        # Decide whether to run hand detection this frame
        run_hand = False
        if not pink_found and HAND_DETECT_ON_LOSS:
            # Pink is lost — we NEED hand tracking for prediction
            run_hand = True
        elif self._frame_count % HAND_DETECT_INTERVAL == 0:
            # Pink is found — run hand occasionally for offset learning
            run_hand = True

        if run_hand:
            hand_x, hand_y, hand_found, landmarks = self.hand.detect(frame)
            self._last_hand_result = (hand_x, hand_y, hand_found, landmarks)
        else:
            hand_x, hand_y, hand_found, landmarks = self._last_hand_result

        return {
            "pink_x": pink_x,
            "pink_y": pink_y,
            "pink_found": pink_found,
            "hand_x": hand_x,
            "hand_y": hand_y,
            "hand_found": hand_found,
            "hand_landmarks": landmarks,
        }

    def release(self):
        self.hand.release()

    def __del__(self):
        self.release()
