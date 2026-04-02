"""
Hand Predictor Module
=====================
Guarantees a smooth, uninterrupted crosshair position even when the
pink marker is occluded. Uses a 3-tier fallback:

  Tier 1: Pink ring visible         → use directly (best accuracy)
  Tier 2: Ring lost, hand visible   → predict via learned wrist-to-ring offset
  Tier 3: Both lost                 → extrapolate with decaying velocity

Data Flow:  detection.py → hand_predictor.py → smoother.py
"""

import numpy as np
from collections import deque
from utils.config import (
    OFFSET_BUFFER_SIZE,
    VELOCITY_DECAY,
    EXTRAPOLATION_DECAY,
    MAX_EXTRAPOLATION_FRAMES,
)


class HandPredictor:
    """
    Predicts the pink ring position when it's not visible, using:
    1. Learned offset between wrist and ring (when both visible)
    2. Velocity-based extrapolation (when both lost)

    Offset Learning:
        Whenever BOTH pink ring and hand are visible, the spatial offset
        between them is recorded into a circular buffer. The running
        average of this buffer is the "learned offset". This adapts
        to different grip styles and orientations.

    Prediction:
        When the pink ring disappears but the hand is still visible,
        the predicted position = wrist + learned_offset + velocity_component.

    Extrapolation:
        When BOTH signals are lost, the predictor uses the last known
        velocity with a decay factor, up to MAX_EXTRAPOLATION_FRAMES.
    """

    def __init__(self):
        # Circular buffer for offset learning
        self._offset_buffer_x = deque(maxlen=OFFSET_BUFFER_SIZE)
        self._offset_buffer_y = deque(maxlen=OFFSET_BUFFER_SIZE)

        # Velocity tracking (computed from the last 2 positions)
        self._prev_x = None
        self._prev_y = None
        self._vel_x = 0.0
        self._vel_y = 0.0

        # Extrapolation state
        self._last_known_x = 0.0
        self._last_known_y = 0.0
        self._extrapolation_frames = 0

        # Track which tier was used (for debug/test)
        self.last_tier = 0

    def update(self, pink_x, pink_y, pink_found, hand_x, hand_y, hand_found):
        """
        Process a frame's detection results and return the best
        estimated position of the pink ring.

        Args:
            pink_x, pink_y: Pink ring centroid (0,0 if not found)
            pink_found:     Whether the pink ring was detected
            hand_x, hand_y: Wrist position (0,0 if not found)
            hand_found:     Whether the hand/wrist was detected

        Returns:
            tuple: (best_x, best_y, source)
                - best_x (float): Best estimated X coordinate
                - best_y (float): Best estimated Y coordinate
                - source (str):   "pink" | "predicted" | "extrapolated" | "frozen"
        """

        # ── TIER 1: Pink ring visible ──────────────────────────────────
        if pink_found:
            self.last_tier = 1

            # Learn the offset if hand is also visible
            if hand_found:
                offset_dx = pink_x - hand_x
                offset_dy = pink_y - hand_y
                self._offset_buffer_x.append(offset_dx)
                self._offset_buffer_y.append(offset_dy)

            # Update velocity from successive positions
            if self._prev_x is not None:
                self._vel_x = pink_x - self._prev_x
                self._vel_y = pink_y - self._prev_y

            self._prev_x = float(pink_x)
            self._prev_y = float(pink_y)
            self._last_known_x = float(pink_x)
            self._last_known_y = float(pink_y)
            self._extrapolation_frames = 0

            return float(pink_x), float(pink_y), "pink"

        # ── TIER 2: Ring lost, hand visible → predict ──────────────────
        if hand_found and len(self._offset_buffer_x) > 0:
            self.last_tier = 2

            # Use learned average offset
            avg_dx = np.mean(self._offset_buffer_x)
            avg_dy = np.mean(self._offset_buffer_y)

            pred_x = hand_x + avg_dx
            pred_y = hand_y + avg_dy

            # Add velocity component with decay
            pred_x += self._vel_x * VELOCITY_DECAY
            pred_y += self._vel_y * VELOCITY_DECAY

            # Decay velocity over time
            self._vel_x *= VELOCITY_DECAY
            self._vel_y *= VELOCITY_DECAY

            # Update tracking state
            self._prev_x = pred_x
            self._prev_y = pred_y
            self._last_known_x = pred_x
            self._last_known_y = pred_y
            self._extrapolation_frames = 0

            return pred_x, pred_y, "predicted"

        # ── TIER 3: Both lost → extrapolate ────────────────────────────
        if self._extrapolation_frames < MAX_EXTRAPOLATION_FRAMES:
            self.last_tier = 3

            self._extrapolation_frames += 1

            # Continue with decaying velocity
            self._vel_x *= EXTRAPOLATION_DECAY
            self._vel_y *= EXTRAPOLATION_DECAY

            self._last_known_x += self._vel_x
            self._last_known_y += self._vel_y

            return self._last_known_x, self._last_known_y, "extrapolated"

        # ── FROZEN: Past max extrapolation ─────────────────────────────
        self.last_tier = 4
        return self._last_known_x, self._last_known_y, "frozen"

    @property
    def has_learned_offset(self):
        """True if enough offset samples have been collected."""
        return len(self._offset_buffer_x) >= 5

    @property
    def learned_offset(self):
        """Current average offset (dx, dy) from wrist to pink ring."""
        if len(self._offset_buffer_x) == 0:
            return 0.0, 0.0
        return float(np.mean(self._offset_buffer_x)), float(np.mean(self._offset_buffer_y))
