"""
Audio Detector Module
=====================
Runs a non-blocking background thread monitoring the microphone.
When RMS amplitude exceeds the threshold, sets bang_detected = True.
A cooldown timer prevents rapid re-triggering.

Used as an alternative fire trigger (clap / cap gun sound).

Data Flow:  Background thread → events.py reads bang_detected flag
"""

import time
import threading
import numpy as np

from utils.config import (
    AUDIO_SAMPLE_RATE,
    AUDIO_BLOCK_SIZE,
    AUDIO_THRESHOLD,
    AUDIO_COOLDOWN_MS,
)


class AudioDetector:
    """
    Background microphone monitor that detects loud sounds (bangs).

    Runs in a separate thread so it never blocks the main game loop.
    Uses sounddevice for continuous mic input streaming.

    Usage:
        detector = AudioDetector()
        detector.start()
        ...
        if detector.bang_detected:
            # handle shot
            detector.reset()
        ...
        detector.stop()
    """

    def __init__(self, threshold=None, cooldown_ms=None):
        self.threshold = threshold or AUDIO_THRESHOLD
        self.cooldown_ms = cooldown_ms or AUDIO_COOLDOWN_MS

        self._bang_detected = False
        self._last_bang_time = 0.0
        self._running = False
        self._thread = None
        self._stream = None
        self._lock = threading.Lock()

    @property
    def bang_detected(self):
        """Check if a bang was detected since last reset."""
        with self._lock:
            return self._bang_detected

    def reset(self):
        """Clear the bang flag after it's been consumed."""
        with self._lock:
            self._bang_detected = False

    def start(self):
        """Start the background mic monitoring thread."""
        if self._running:
            return

        self._running = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        print(f"[AudioDetector] Started (threshold={self.threshold}, cooldown={self.cooldown_ms}ms)")

    def stop(self):
        """Stop the background thread and close the mic stream."""
        self._running = False
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        print("[AudioDetector] Stopped")

    def _run(self):
        """Background thread: continuously read mic and check RMS."""
        try:
            import sounddevice as sd
        except ImportError:
            print("[AudioDetector] sounddevice not available — audio detection disabled")
            return

        try:
            self._stream = sd.InputStream(
                samplerate=AUDIO_SAMPLE_RATE,
                blocksize=AUDIO_BLOCK_SIZE,
                channels=1,
                dtype="float32",
            )
            self._stream.start()
        except Exception as e:
            print(f"[AudioDetector] Failed to open mic: {e}")
            return

        while self._running:
            try:
                data, overflowed = self._stream.read(AUDIO_BLOCK_SIZE)
                if overflowed:
                    continue

                # Compute RMS (Root Mean Square) amplitude
                rms = float(np.sqrt(np.mean(data ** 2)))

                now = time.time() * 1000  # ms

                if rms > self.threshold:
                    # Check cooldown
                    if (now - self._last_bang_time) >= self.cooldown_ms:
                        with self._lock:
                            self._bang_detected = True
                        self._last_bang_time = now

            except Exception:
                if not self._running:
                    break
                time.sleep(0.01)

    def __del__(self):
        self.stop()
