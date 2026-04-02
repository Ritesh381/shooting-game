"""
Events Module
=============
READY/FIRED state machine with debounce logic.

State transitions:
  READY + Ring disappears (6+ frames)  → FIRED, emit SHOT
  READY + Audio bang detected          → FIRED, emit SHOT
  FIRED + Ring reappears (2+ frames)   → READY, emit RELOAD

Emits game events: "SHOT", "RELOAD", or None each frame.

Data Flow:  detection.py + audio_detector.py → events.py → game/engine.py
"""

import time
from utils.config import (
    SHOT_DEBOUNCE_FRAMES,
    RELOAD_DEBOUNCE_FRAMES,
    AUDIO_COOLDOWN_MS,
)


# Gun states
STATE_READY = "READY"
STATE_FIRED = "FIRED"

# Events emitted
EVENT_SHOT = "SHOT"
EVENT_RELOAD = "RELOAD"


class EventMachine:
    """
    Two-state machine (READY / FIRED) with debounce counters.

    Prevents false fires from momentary tracking blinks (1-2 frames)
    by requiring 6 consecutive frames of ring-not-found before firing.
    Reload is snappier at only 2 frames of ring-found required.
    """

    def __init__(self):
        self.state = STATE_READY
        self._lost_count = 0        # Consecutive frames pink NOT found
        self._found_count = 0       # Consecutive frames pink found
        self._last_shot_time = 0.0  # For audio cooldown

    def update(self, pink_found, bang_detected=False):
        """
        Process one frame's detection result and optional audio trigger.

        Args:
            pink_found (bool):    Whether the pink ring was detected this frame
            bang_detected (bool): Whether the audio detector flagged a bang

        Returns:
            str or None: EVENT_SHOT, EVENT_RELOAD, or None
        """
        event = None
        now = time.time() * 1000  # ms

        if pink_found:
            self._found_count += 1
            self._lost_count = 0
        else:
            self._lost_count += 1
            self._found_count = 0

        # ── State: READY ───────────────────────────────────────────────
        if self.state == STATE_READY:

            # Visual shot: ring lost for SHOT_DEBOUNCE_FRAMES
            if self._lost_count >= SHOT_DEBOUNCE_FRAMES:
                self.state = STATE_FIRED
                self._last_shot_time = now
                event = EVENT_SHOT

            # Audio shot: bang detected (with cooldown check)
            elif bang_detected and (now - self._last_shot_time) >= AUDIO_COOLDOWN_MS:
                self.state = STATE_FIRED
                self._last_shot_time = now
                event = EVENT_SHOT

        # ── State: FIRED ───────────────────────────────────────────────
        elif self.state == STATE_FIRED:

            # Reload: ring found for RELOAD_DEBOUNCE_FRAMES
            if self._found_count >= RELOAD_DEBOUNCE_FRAMES:
                self.state = STATE_READY
                event = EVENT_RELOAD

        return event

    def reset(self):
        """Reset state machine (e.g., on game restart)."""
        self.state = STATE_READY
        self._lost_count = 0
        self._found_count = 0
        self._last_shot_time = 0.0
