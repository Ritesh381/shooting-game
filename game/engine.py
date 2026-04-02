"""
Game Engine Module
==================
Core game state manager: score, ammo, target spawning, hit detection,
timer, and lifecycle management.

Maintains a single GameState that is the ground truth for everything
rendered and updated each frame.

Data Flow:  events.py → game/engine.py → game/render.py
"""

import time
import math
import random
from utils.config import (
    GAME_DURATION,
    STARTING_AMMO,
    SPAWN_INTERVAL,
    MAX_TARGETS,
    TARGET_LIFETIME,
    MIN_TARGET_RADIUS,
    MAX_TARGET_RADIUS,
    TARGET_EDGE_PADDING,
    SCREEN_WIDTH,
    SCREEN_HEIGHT,
    SCORE_HIT_LARGE,
    SCORE_HIT_SMALL,
    SCORE_MISS_PENALTY,
    SCORE_EXPIRE_PENALTY,
    PARTICLE_LIFETIME,
    SCORE_POP_LIFETIME,
    FIRE_FLASH_LIFETIME,
    COLOR_SCORE_POP,
)
from game.target import Target, Particle, FloatingText, BulletHole, create_particle_burst


# Game phases
PHASE_START = "START"
PHASE_PLAYING = "PLAYING"
PHASE_GAME_OVER = "GAME_OVER"


class GameEngine:
    """
    Manages the complete game state and logic.

    Call update() once per frame to advance all game systems:
    - Target spawning and expiry
    - Particle and text effect lifecycle
    - Timer countdown
    """

    def __init__(self):
        self.reset()

    def reset(self):
        """Reset all game state for a new round."""
        self.phase = PHASE_START
        self.score = 0
        self.ammo = STARTING_AMMO
        self.targets = []
        self.particles = []
        self.floating_texts = []
        self.bullet_holes = []

        # Gun visual state
        self.gun_state = "READY"    # "READY" or "FIRED"
        self.fire_flash_timer = 0   # Frames remaining for "FIRE!" flash

        # Timing
        self.game_start_time = 0.0
        self.time_remaining = GAME_DURATION
        self.last_spawn_time = 0.0

        # Stats
        self.shots_fired = 0
        self.hits = 0

    def start_game(self):
        """Transition from START screen to active gameplay."""
        self.reset()
        self.phase = PHASE_PLAYING
        self.game_start_time = time.time()
        self.last_spawn_time = time.time()
        print("[Engine] Game started!")

    def update(self, cursor_x, cursor_y, event=None):
        """
        Advance game state by one frame.

        Args:
            cursor_x, cursor_y: Current crosshair position (screen space)
            event: "SHOT", "RELOAD", or None from EventMachine

        Returns:
            dict: Frame state for the renderer
        """
        if self.phase != PHASE_PLAYING:
            return self._build_frame_state(cursor_x, cursor_y)

        now = time.time()

        # ── Timer ──────────────────────────────────────────────────────
        elapsed = now - self.game_start_time
        self.time_remaining = max(0.0, GAME_DURATION - elapsed)

        if self.time_remaining <= 0:
            self.phase = PHASE_GAME_OVER
            print(f"[Engine] Game over! Score: {self.score}")
            return self._build_frame_state(cursor_x, cursor_y)

        # ── Handle events ──────────────────────────────────────────────
        if event == "SHOT":
            self._handle_shot(cursor_x, cursor_y)
        elif event == "RELOAD":
            self._handle_reload()

        # ── Spawn targets ──────────────────────────────────────────────
        if (now - self.last_spawn_time) >= SPAWN_INTERVAL:
            if len([t for t in self.targets if t.alive]) < MAX_TARGETS:
                self._spawn_target()
            self.last_spawn_time = now

        # ── Expire old targets ─────────────────────────────────────────
        for target in self.targets:
            if target.alive and target.expired:
                target.alive = False
                if SCORE_EXPIRE_PENALTY != 0:
                    self.score += SCORE_EXPIRE_PENALTY
                    self.floating_texts.append(FloatingText(
                        x=target.x, y=target.y - target.radius,
                        text=str(SCORE_EXPIRE_PENALTY),
                        color=(255, 80, 80),
                        life=SCORE_POP_LIFETIME,
                        max_life=SCORE_POP_LIFETIME,
                    ))

        # Clean up dead targets
        self.targets = [t for t in self.targets if t.alive]

        # ── Update particles ───────────────────────────────────────────
        for p in self.particles:
            p.update()
        self.particles = [p for p in self.particles if p.life > 0]

        # ── Update floating texts ──────────────────────────────────────
        for ft in self.floating_texts:
            ft.update()
        self.floating_texts = [ft for ft in self.floating_texts if ft.life > 0]

        # ── Fire flash countdown ───────────────────────────────────────
        if self.fire_flash_timer > 0:
            self.fire_flash_timer -= 1

        return self._build_frame_state(cursor_x, cursor_y)

    def _handle_shot(self, cx, cy):
        """Process a SHOT event — check for hits."""
        self.gun_state = "FIRED"
        self.fire_flash_timer = FIRE_FLASH_LIFETIME
        self.shots_fired += 1

        if self.ammo <= 0:
            return

        self.ammo -= 1

        # Leave a bullet hole at the point of firing
        self.bullet_holes.append(BulletHole(cx, cy))

        # Check hit against all alive targets — find nearest
        hit_target = None
        nearest_dist = float('inf')
        nearest_target = None

        for target in self.targets:
            if not target.alive:
                continue
            
            # Calculate dynamic hitbox + 20px forgiveness for tracking
            hitbox_radius = target.radius + 20.0
            
            dist = math.sqrt((cx - target.x) ** 2 + (cy - target.y) ** 2)

            # Track nearest for debug output
            if dist < nearest_dist:
                nearest_dist = dist
                nearest_target = target

            if dist <= hitbox_radius:
                hit_target = target
                break  # First hit only

        # Debug: always print shot info
        if nearest_target:
            print(f"  [SHOT] aim=({cx},{cy}) nearest_target=({nearest_target.x:.0f},{nearest_target.y:.0f}) "
                  f"dist={nearest_dist:.0f} hitbox={nearest_target.radius+20:.0f} "
                  f"{'HIT!' if hit_target else 'MISS'}")
        else:
            print(f"  [SHOT] aim=({cx},{cy}) — no targets on screen")

        if hit_target is not None:
            hit_target.alive = False
            self.hits += 1
            self.score += hit_target.points

            # Spawn particle burst at target position
            self.particles.extend(
                create_particle_burst(hit_target.x, hit_target.y, count=15, lifetime=PARTICLE_LIFETIME)
            )

            # Floating score text
            self.floating_texts.append(FloatingText(
                x=hit_target.x, y=hit_target.y - hit_target.radius,
                text=f"+{hit_target.points}",
                color=COLOR_SCORE_POP,
                life=SCORE_POP_LIFETIME,
                max_life=SCORE_POP_LIFETIME,
            ))

    def _handle_reload(self):
        """Process a RELOAD event — restore ammo."""
        self.gun_state = "READY"
        self.ammo = STARTING_AMMO

    def _spawn_target(self):
        """Spawn a new target at a random position with random size."""
        radius = random.uniform(MIN_TARGET_RADIUS, MAX_TARGET_RADIUS)
        x = random.uniform(TARGET_EDGE_PADDING + radius,
                           SCREEN_WIDTH - TARGET_EDGE_PADDING - radius)
        y = random.uniform(TARGET_EDGE_PADDING + radius,
                           SCREEN_HEIGHT - TARGET_EDGE_PADDING - radius)

        # Points scale inversely with radius — small = harder = more points
        # Linear interpolation: radius=30 → 25pts, radius=70 → 10pts
        t = (radius - MIN_TARGET_RADIUS) / (MAX_TARGET_RADIUS - MIN_TARGET_RADIUS)
        points = int(SCORE_HIT_SMALL + t * (SCORE_HIT_LARGE - SCORE_HIT_SMALL))

        target = Target(
            x=x, y=y,
            radius=radius,
            spawn_time=time.time(),
            lifetime=TARGET_LIFETIME,
            points=points,
        )
        self.targets.append(target)

    def _build_frame_state(self, cursor_x, cursor_y):
        """Package current state for the renderer."""
        return {
            "phase": self.phase,
            "score": self.score,
            "ammo": self.ammo,
            "max_ammo": STARTING_AMMO,
            "targets": self.targets,
            "particles": self.particles,
            "floating_texts": self.floating_texts,
            "bullet_holes": self.bullet_holes,
            "gun_state": self.gun_state,
            "fire_flash_timer": self.fire_flash_timer,
            "time_remaining": self.time_remaining,
            "cursor_x": cursor_x,
            "cursor_y": cursor_y,
            "shots_fired": self.shots_fired,
            "hits": self.hits,
        }
