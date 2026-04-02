"""
Camera Module
=============
Handles webcam capture, frame flipping (mirror mode), and resizing.

Data Flow:  main.py calls read_frame() → returns raw BGR frame (640×480, flipped)
Next:       Frame goes to detection.py
"""

import cv2
from utils.config import CAMERA_INDEX, CAMERA_WIDTH, CAMERA_HEIGHT, CAMERA_FPS


class Camera:
    """Manages OpenCV VideoCapture lifecycle and frame acquisition."""

    def __init__(self):
        self.cap = cv2.VideoCapture(CAMERA_INDEX)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
        self.cap.set(cv2.CAP_PROP_FPS, CAMERA_FPS)

        if not self.cap.isOpened():
            raise RuntimeError(
                f"Cannot open camera at index {CAMERA_INDEX}. "
                "Check that your webcam is connected and not in use by another app."
            )

        # Read actual resolution (camera may not honor requested values)
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"[Camera] Opened device {CAMERA_INDEX} at {self.width}x{self.height}")

    def read_frame(self):
        """
        Capture a single frame from the webcam.

        Returns:
            frame (numpy.ndarray | None): BGR frame, horizontally flipped
                for mirror-mode (moving gun right → crosshair moves right).
                Returns None if capture fails.
        """
        ret, frame = self.cap.read()
        if not ret or frame is None:
            return None

        # Mirror flip so physical movement matches screen direction
        frame = cv2.flip(frame, 1)
        return frame

    def release(self):
        """Release the webcam resource."""
        if self.cap.isOpened():
            self.cap.release()
            print("[Camera] Released")

    def __del__(self):
        self.release()
