"""
Mapping Module
==============
Transforms coordinates from camera pixel space (640×480) to game
screen space (1280×720). Supports two modes:

  1. Linear scaling (default) — simple proportional mapping with X-mirroring
  2. Homography transform     — perspective-corrected via 4-point calibration

Data Flow:  smoother.py → mapping.py → events.py / engine.py
"""

import os
import numpy as np
import cv2
from utils.config import (
    CAMERA_WIDTH,
    CAMERA_HEIGHT,
    SCREEN_WIDTH,
    SCREEN_HEIGHT,
    USE_HOMOGRAPHY,
    CALIBRATION_FILE,
)


class CoordinateMapper:
    """
    Maps smoothed camera-space coordinates to game screen-space.

    Linear mode:
        screen_x = (camera_x / CAMERA_WIDTH) * SCREEN_WIDTH
        screen_y = (camera_y / CAMERA_HEIGHT) * SCREEN_HEIGHT

    The frame is already flipped (mirror mode) in camera.py, so no
    additional X-axis flip is needed here.

    Homography mode:
        Uses a 3×3 perspective matrix from calibration to correct
        for the webcam's angled viewpoint.
    """

    def __init__(self):
        self._homography_matrix = None

        # Try to load saved calibration if homography is enabled
        if USE_HOMOGRAPHY:
            self._load_calibration()

    def map(self, camera_x, camera_y):
        """
        Map camera coordinates to screen coordinates.

        Args:
            camera_x (float): X in camera space (0 .. CAMERA_WIDTH)
            camera_y (float): Y in camera space (0 .. CAMERA_HEIGHT)

        Returns:
            tuple: (screen_x, screen_y) clamped to screen bounds
        """
        if self._homography_matrix is not None:
            # Perspective transform using homography
            point = np.array([[[camera_x, camera_y]]], dtype=np.float32)
            transformed = cv2.perspectiveTransform(point, self._homography_matrix)
            sx = float(transformed[0][0][0])
            sy = float(transformed[0][0][1])
        else:
            # Simple linear scaling
            sx = (camera_x / CAMERA_WIDTH) * SCREEN_WIDTH
            sy = (camera_y / CAMERA_HEIGHT) * SCREEN_HEIGHT

        # Clamp to screen bounds
        sx = max(0, min(SCREEN_WIDTH - 1, sx))
        sy = max(0, min(SCREEN_HEIGHT - 1, sy))

        return int(sx), int(sy)

    def calibrate(self, camera_points, screen_points):
        """
        Compute homography from matched point pairs.

        Args:
            camera_points: List of (x, y) tuples in camera space
            screen_points: List of (x, y) tuples in screen space
                           (must be same length, >= 4 pairs)

        Returns:
            bool: True if calibration succeeded
        """
        if len(camera_points) < 4 or len(screen_points) < 4:
            print("[Mapper] Need at least 4 point pairs for calibration")
            return False

        src = np.array(camera_points, dtype=np.float32)
        dst = np.array(screen_points, dtype=np.float32)

        M, mask = cv2.findHomography(src, dst)
        if M is None:
            print("[Mapper] Homography computation failed")
            return False

        self._homography_matrix = M
        self._save_calibration()
        print("[Mapper] Calibration complete — homography saved")
        return True

    def _save_calibration(self):
        """Save homography matrix to disk."""
        if self._homography_matrix is not None:
            np.savez(CALIBRATION_FILE, homography=self._homography_matrix)
            print(f"[Mapper] Saved calibration to {CALIBRATION_FILE}")

    def _load_calibration(self):
        """Load saved homography matrix from disk."""
        if os.path.exists(CALIBRATION_FILE):
            data = np.load(CALIBRATION_FILE)
            self._homography_matrix = data["homography"]
            print(f"[Mapper] Loaded calibration from {CALIBRATION_FILE}")
        else:
            print(f"[Mapper] No calibration file found — using linear mapping")

    @property
    def is_calibrated(self):
        """Whether a homography matrix is loaded."""
        return self._homography_matrix is not None
