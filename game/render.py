"""
Render Module
=============
All pygame-ce draw calls: background, targets, particles, floating
score text, crosshair, HUD (score, ammo, timer), and event flashes.

Render layers (drawn back-to-front):
  1. Background (solid dark or webcam feed)
  2. Targets (pulsing red circles with white outline)
  3. Particles (expanding/fading hit effects)
  4. Floating score pop-ups (+10, +25)
  5. Crosshair (green=READY, red=FIRED)
  6. HUD (score, ammo dots, timer)
  7. Event flash ("FIRE!" overlay)
  8. Start / Game Over screens

Data Flow:  game/engine.py → game/render.py → pygame display
"""

import math
import pygame
import cv2
import numpy as np
from utils.config import (
    SCREEN_WIDTH,
    SCREEN_HEIGHT,
    TARGET_FPS,
    COLOR_BG,
    COLOR_CROSSHAIR_READY,
    COLOR_CROSSHAIR_FIRED,
    COLOR_TARGET,
    COLOR_TARGET_OUTLINE,
    COLOR_HUD_TEXT,
    COLOR_SCORE_POP,
    COLOR_FIRE_FLASH,
    COLOR_AMMO_LOADED,
    COLOR_AMMO_SPENT,
    CROSSHAIR_LENGTH,
    CROSSHAIR_THICKNESS,
    CROSSHAIR_DOT_RADIUS,
    STARTING_AMMO,
    GAME_DURATION,
)
from game.engine import PHASE_START, PHASE_PLAYING, PHASE_GAME_OVER


class Renderer:
    """
    Pygame-ce rendering engine for the gun tracking game.

    Handles window creation, all visual layers, and frame presentation.
    """

    def __init__(self):
        pygame.init()
        pygame.display.set_caption("Gun Tracking Game")

        self.screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
        self.clock = pygame.Clock()

        # Fonts
        self.font_large = pygame.font.SysFont("Arial", 64, bold=True)
        self.font_medium = pygame.font.SysFont("Arial", 36, bold=True)
        self.font_small = pygame.font.SysFont("Arial", 24)
        self.font_hud = pygame.font.SysFont("Arial", 28, bold=True)
        self.font_score_pop = pygame.font.SysFont("Arial", 22, bold=True)

    def render(self, frame_state, camera_frame=None):
        """
        Render one complete frame.

        Args:
            frame_state: Dict from GameEngine.update()
            camera_frame: Optional BGR numpy array for background
        """
        phase = frame_state["phase"]

        if phase == PHASE_START:
            self._render_start_screen()
        elif phase == PHASE_GAME_OVER:
            self._render_game_over(frame_state)
        else:
            self._render_gameplay(frame_state, camera_frame)

        pygame.display.flip()
        self.clock.tick(TARGET_FPS)

    # ═══════════════════════════════════════════════════════════════════
    # GAMEPLAY RENDERING
    # ═══════════════════════════════════════════════════════════════════

    def _render_gameplay(self, state, camera_frame):
        """Render all gameplay layers."""

        # Layer 1: Background
        if camera_frame is not None:
            self._draw_camera_bg(camera_frame)
        else:
            self.screen.fill(COLOR_BG)

        # Layer 2: Bullet Holes (drawn behind targets)
        if "bullet_holes" in state:
            self._draw_bullet_holes(state["bullet_holes"])

        # Layer 3: Targets
        self._draw_targets(state["targets"])

        # Layer 3: Particles
        self._draw_particles(state["particles"])

        # Layer 4: Floating score texts
        self._draw_floating_texts(state["floating_texts"])

        # Layer 5: Crosshair
        self._draw_crosshair(
            state["cursor_x"], state["cursor_y"], state["gun_state"]
        )

        # Layer 6: HUD
        self._draw_hud(state)

        # Layer 7: Fire flash
        if state["fire_flash_timer"] > 0:
            self._draw_fire_flash(state["fire_flash_timer"])

    def _draw_camera_bg(self, frame):
        """Render the webcam feed as the background."""
        # Convert BGR to RGB and resize to screen
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (SCREEN_WIDTH, SCREEN_HEIGHT))
        # Transpose for pygame (H,W,C) → (W,H,C)
        surface = pygame.surfarray.make_surface(np.transpose(rgb, (1, 0, 2)))

        # Darken the feed slightly so game elements pop
        dark_overlay = pygame.Surface((SCREEN_WIDTH, SCREEN_HEIGHT), pygame.SRCALPHA)
        dark_overlay.fill((0, 0, 0, 100))
        self.screen.blit(surface, (0, 0))
        self.screen.blit(dark_overlay, (0, 0))

    def _draw_bullet_holes(self, bullet_holes):
        """Draw all bullet holes across the background."""
        for hole in bullet_holes:
            # Draw a dark gray circle for the bullet hole
            pygame.draw.circle(
                self.screen, hole.color,
                (int(hole.x), int(hole.y)), int(hole.radius)
            )
            # Add a slight black inner shadow/outline to make it pop like a hole
            pygame.draw.circle(
                self.screen, (30, 30, 30),
                (int(hole.x), int(hole.y)), int(hole.radius), 1
            )

    def _draw_targets(self, targets):
        """Draw all alive targets with pulsing animation."""
        for target in targets:
            if not target.alive:
                continue

            # Pulsing: radius varies with urgency
            pulse = 1.0 + 0.15 * math.sin(target.age * (3 + target.urgency * 8))
            draw_radius = int(target.radius * pulse)

            # Color shifts toward brighter as urgency increases
            urgency = target.urgency
            r = min(255, int(COLOR_TARGET[0] + urgency * 35))
            g = max(0, int(COLOR_TARGET[1] - urgency * 30))
            b = max(0, int(COLOR_TARGET[2] - urgency * 30))

            # Outer glow (semi-transparent larger circle)
            glow_surf = pygame.Surface((draw_radius * 4, draw_radius * 4), pygame.SRCALPHA)
            glow_alpha = int(40 + urgency * 40)
            pygame.draw.circle(
                glow_surf, (r, g, b, glow_alpha),
                (draw_radius * 2, draw_radius * 2), draw_radius + 8
            )
            self.screen.blit(glow_surf,
                             (int(target.x) - draw_radius * 2,
                              int(target.y) - draw_radius * 2))

            # Target body
            pygame.draw.circle(
                self.screen, (r, g, b),
                (int(target.x), int(target.y)), draw_radius
            )
            # White outline
            pygame.draw.circle(
                self.screen, COLOR_TARGET_OUTLINE,
                (int(target.x), int(target.y)), draw_radius, 3
            )

            # Inner ring
            if draw_radius > 20:
                pygame.draw.circle(
                    self.screen, COLOR_TARGET_OUTLINE,
                    (int(target.x), int(target.y)), draw_radius // 2, 2
                )
                # Bullseye dot
                pygame.draw.circle(
                    self.screen, COLOR_TARGET_OUTLINE,
                    (int(target.x), int(target.y)), 4
                )

            # Points label
            pts_text = self.font_small.render(
                str(target.points), True, (255, 255, 255)
            )
            self.screen.blit(
                pts_text,
                (int(target.x) - pts_text.get_width() // 2,
                 int(target.y) + draw_radius + 5)
            )

    def _draw_particles(self, particles):
        """Draw all active particles with fading opacity."""
        for p in particles:
            if p.life <= 0:
                continue
            alpha = int(255 * p.opacity)
            radius = max(1, int(p.radius))

            # Use SRCALPHA surface for fading
            surf = pygame.Surface((radius * 2, radius * 2), pygame.SRCALPHA)
            color = (*p.color, alpha)
            pygame.draw.circle(surf, color, (radius, radius), radius)
            self.screen.blit(surf, (int(p.x) - radius, int(p.y) - radius))

    def _draw_floating_texts(self, texts):
        """Draw rising/fading score pop-ups."""
        for ft in texts:
            if ft.life <= 0:
                continue
            alpha = int(255 * ft.opacity)
            text_surf = self.font_score_pop.render(ft.text, True, ft.color)
            # Apply alpha via intermediate surface
            alpha_surf = pygame.Surface(text_surf.get_size(), pygame.SRCALPHA)
            alpha_surf.fill((255, 255, 255, alpha))
            text_surf.blit(alpha_surf, (0, 0), special_flags=pygame.BLEND_RGBA_MULT)
            self.screen.blit(
                text_surf,
                (int(ft.x) - text_surf.get_width() // 2, int(ft.y))
            )

    def _draw_crosshair(self, cx, cy, gun_state):
        """Draw the crosshair — green (READY) or red (FIRED)."""
        color = COLOR_CROSSHAIR_READY if gun_state == "READY" else COLOR_CROSSHAIR_FIRED
        cx, cy = int(cx), int(cy)

        # Horizontal line
        pygame.draw.line(
            self.screen, color,
            (cx - CROSSHAIR_LENGTH, cy), (cx + CROSSHAIR_LENGTH, cy),
            CROSSHAIR_THICKNESS
        )
        # Vertical line
        pygame.draw.line(
            self.screen, color,
            (cx, cy - CROSSHAIR_LENGTH), (cx, cy + CROSSHAIR_LENGTH),
            CROSSHAIR_THICKNESS
        )
        # Centre dot
        pygame.draw.circle(self.screen, color, (cx, cy), CROSSHAIR_DOT_RADIUS)

        # Outer ring for visibility
        pygame.draw.circle(self.screen, color, (cx, cy), CROSSHAIR_LENGTH, 1)

    def _draw_hud(self, state):
        """Draw the heads-up display: score, ammo, timer."""
        # ── Score (top-left) ───────────────────────────────────────
        score_text = self.font_hud.render(
            f"Score: {state['score']}", True, COLOR_HUD_TEXT
        )
        # Semi-transparent background bar
        hud_bg = pygame.Surface((SCREEN_WIDTH, 45), pygame.SRCALPHA)
        hud_bg.fill((0, 0, 0, 120))
        self.screen.blit(hud_bg, (0, 0))

        self.screen.blit(score_text, (15, 8))

        # ── Timer (top-centre) ─────────────────────────────────────
        time_left = state["time_remaining"]
        timer_color = COLOR_HUD_TEXT if time_left > 10 else (255, 80, 80)
        timer_text = self.font_hud.render(
            f"{int(time_left)}s", True, timer_color
        )
        self.screen.blit(
            timer_text,
            (SCREEN_WIDTH // 2 - timer_text.get_width() // 2, 8)
        )

        # ── Ammo (top-right) ──────────────────────────────────────
        ammo = state["ammo"]
        max_ammo = state["max_ammo"]
        ammo_start_x = SCREEN_WIDTH - 20 - max_ammo * 25
        for i in range(max_ammo):
            dot_x = ammo_start_x + i * 25
            dot_y = 22
            if i < ammo:
                pygame.draw.circle(self.screen, COLOR_AMMO_LOADED, (dot_x, dot_y), 8)
                pygame.draw.circle(self.screen, (255, 255, 255), (dot_x, dot_y), 8, 1)
            else:
                pygame.draw.circle(self.screen, COLOR_AMMO_SPENT, (dot_x, dot_y), 8)
                # Draw X for spent
                pygame.draw.line(self.screen, (180, 40, 40),
                                 (dot_x - 4, dot_y - 4), (dot_x + 4, dot_y + 4), 2)
                pygame.draw.line(self.screen, (180, 40, 40),
                                 (dot_x + 4, dot_y - 4), (dot_x - 4, dot_y + 4), 2)

    def _draw_fire_flash(self, timer):
        """Draw the 'FIRE!' text overlay with decay."""
        alpha = int(255 * (timer / 20.0))
        text = self.font_large.render("FIRE!", True, COLOR_FIRE_FLASH)
        alpha_surf = pygame.Surface(text.get_size(), pygame.SRCALPHA)
        alpha_surf.fill((255, 255, 255, alpha))
        text.blit(alpha_surf, (0, 0), special_flags=pygame.BLEND_RGBA_MULT)
        self.screen.blit(
            text,
            (SCREEN_WIDTH // 2 - text.get_width() // 2,
             SCREEN_HEIGHT // 2 - text.get_height() // 2 - 80)
        )

    # ═══════════════════════════════════════════════════════════════════
    # START / GAME OVER SCREENS
    # ═══════════════════════════════════════════════════════════════════

    def _render_start_screen(self):
        """Render the start/title screen."""
        self.screen.fill((10, 10, 20))

        # Title
        title = self.font_large.render("GUN TRACKING GAME", True, (255, 255, 255))
        self.screen.blit(title, (SCREEN_WIDTH // 2 - title.get_width() // 2, 180))

        # Subtitle
        sub = self.font_medium.render("Aim. Shoot. Score.", True, (150, 150, 200))
        self.screen.blit(sub, (SCREEN_WIDTH // 2 - sub.get_width() // 2, 270))

        # Instructions
        instructions = [
            "Point your toy gun at the screen",
            "Cover the pink ring to FIRE",
            "Uncover to RELOAD",
            "",
            "Press SPACE to start",
            "Press C for calibration",
            "Press Q to quit",
        ]
        for i, line in enumerate(instructions):
            color = (200, 200, 200) if line else (0, 0, 0)
            if "SPACE" in line:
                color = COLOR_CROSSHAIR_READY
            text = self.font_small.render(line, True, color)
            self.screen.blit(
                text,
                (SCREEN_WIDTH // 2 - text.get_width() // 2, 360 + i * 35)
            )

        # Animated crosshair preview
        t = pygame.time.get_ticks() / 1000.0
        cx = SCREEN_WIDTH // 2 + int(80 * math.sin(t * 1.5))
        cy = 600 + int(20 * math.cos(t * 2.0))
        self._draw_crosshair(cx, cy, "READY")

    def _render_game_over(self, state):
        """Render the game over screen with stats."""
        self.screen.fill((15, 5, 5))

        # Game Over title
        title = self.font_large.render("GAME OVER", True, (255, 60, 60))
        self.screen.blit(title, (SCREEN_WIDTH // 2 - title.get_width() // 2, 150))

        # Final score
        score_text = self.font_large.render(
            str(state["score"]), True, (255, 255, 255)
        )
        self.screen.blit(score_text, (SCREEN_WIDTH // 2 - score_text.get_width() // 2, 240))

        label = self.font_medium.render("POINTS", True, (150, 150, 150))
        self.screen.blit(label, (SCREEN_WIDTH // 2 - label.get_width() // 2, 310))

        # Stats
        accuracy = 0
        if state["shots_fired"] > 0:
            accuracy = (state["hits"] / state["shots_fired"]) * 100

        stats = [
            f"Shots Fired: {state['shots_fired']}",
            f"Hits: {state['hits']}",
            f"Accuracy: {accuracy:.0f}%",
        ]
        for i, line in enumerate(stats):
            text = self.font_small.render(line, True, (200, 200, 200))
            self.screen.blit(
                text,
                (SCREEN_WIDTH // 2 - text.get_width() // 2, 380 + i * 35)
            )

        # Restart prompt
        restart = self.font_medium.render(
            "Press SPACE to play again", True, COLOR_CROSSHAIR_READY
        )
        self.screen.blit(
            restart,
            (SCREEN_WIDTH // 2 - restart.get_width() // 2, 520)
        )

    def cleanup(self):
        """Shut down pygame."""
        pygame.quit()
