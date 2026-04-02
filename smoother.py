"""
Smoother Module
===============
Applies Exponential Moving Average (EMA) to raw CV coordinates to
remove per-frame jitter (5-15px) without sacrificing responsiveness.

  smooth_x = alpha * raw_x + (1 - alpha) * prev_smooth_x

Key behaviour:
  - Never resets to (0, 0) when detection is lost
  - Holds last known smoothed position during occlusion
  - Alpha is tuneable in config.py (default 0.25)

Data Flow:  hand_predictor.py → smoother.py → mapping.py
"""

from utils.config import SMOOTHING_ALPHA


class Smoother:
    """
    Exponential Moving Average filter for coordinate smoothing.

    Filters out frame-to-frame jitter from raw centroid coordinates
    (typically 5-15px noise from sub-pixel contour fitting, JPEG
    compression artifacts, and minor lighting changes).
    """

    def __init__(self, alpha=None):
        """
        Args:
            alpha (float | None): Smoothing factor (0.0 = frozen, 1.0 = raw).
                Higher = more responsive but jitterier.
                Lower = smoother but laggier.
                Default from config: 0.25
        """
        self.alpha = alpha if alpha is not None else SMOOTHING_ALPHA
        self._smooth_x = None
        self._smooth_y = None

    def smooth(self, raw_x, raw_y):
        """
        Apply EMA smoothing to a new raw position.

        If this is the first call, initialises to the raw values
        (no smoothing on first frame — avoids initial drift from 0,0).

        Args:
            raw_x (float): Unfiltered X coordinate from predictor
            raw_y (float): Unfiltered Y coordinate from predictor

        Returns:
            tuple: (smooth_x, smooth_y) — filtered coordinates
        """
        if self._smooth_x is None:
            # First frame — initialise directly
            self._smooth_x = float(raw_x)
            self._smooth_y = float(raw_y)
        else:
            # EMA: new = alpha * raw + (1-alpha) * previous
            self._smooth_x = self.alpha * raw_x + (1 - self.alpha) * self._smooth_x
            self._smooth_y = self.alpha * raw_y + (1 - self.alpha) * self._smooth_y

        return self._smooth_x, self._smooth_y

    def hold(self):
        """
        Return the last smoothed position WITHOUT updating.

        Called when detection is completely lost and the predictor
        returns a frozen position. Prevents the crosshair from
        drifting toward (0, 0).

        Returns:
            tuple: (smooth_x, smooth_y) — last known position,
                   or (0, 0) if never initialised
        """
        if self._smooth_x is None:
            return 0.0, 0.0
        return self._smooth_x, self._smooth_y

    @property
    def position(self):
        """Current smoothed position as (x, y) tuple."""
        if self._smooth_x is None:
            return 0.0, 0.0
        return self._smooth_x, self._smooth_y

    def reset(self):
        """Reset the smoother state (e.g., on game restart)."""
        self._smooth_x = None
        self._smooth_y = None
