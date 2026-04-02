"""
Target & Particle Dataclasses
=============================
Data structures for game objects with lifecycle management.

Target:   A shootable circle on screen with position, radius,
          lifetime countdown, and point value.
Particle: A visual effect fragment from a hit — has velocity,
          gravity, drag, and fading opacity.
"""

import time
import random
import math
from dataclasses import dataclass, field


@dataclass
class Target:
    """A shootable target circle."""
    x: float                        # Screen X position
    y: float                        # Screen Y position
    radius: float                   # Circle radius in px
    spawn_time: float               # time.time() when spawned
    lifetime: float                 # Seconds before auto-expire
    points: int = 0                 # Points awarded on hit
    alive: bool = True              # False after hit or expired

    @property
    def age(self):
        """Seconds since this target spawned."""
        return time.time() - self.spawn_time

    @property
    def time_remaining(self):
        """Seconds until auto-expiry."""
        return max(0.0, self.lifetime - self.age)

    @property
    def urgency(self):
        """0.0 (just spawned) to 1.0 (about to expire). Used for pulsing."""
        return min(1.0, self.age / self.lifetime)

    @property
    def expired(self):
        """True if lifetime has elapsed."""
        return self.age >= self.lifetime


@dataclass
class Particle:
    """A visual effect fragment spawned on target hit."""
    x: float
    y: float
    vx: float                       # Velocity X (px/frame)
    vy: float                       # Velocity Y (px/frame)
    life: int                       # Frames remaining
    max_life: int                   # Initial life (for fade calc)
    color: tuple = (255, 200, 50)   # RGB
    radius: float = 3.0

    @property
    def opacity(self):
        """1.0 → 0.0 as particle fades."""
        return max(0.0, self.life / self.max_life)

    def update(self):
        """Advance one frame: apply velocity, gravity, drag."""
        self.x += self.vx
        self.y += self.vy
        self.vy += 0.3              # Gravity (downward)
        self.vx *= 0.96             # Air drag
        self.vy *= 0.96
        self.life -= 1
        self.radius *= 0.97         # Shrink slightly


@dataclass
class BulletHole:
    """A gray spot left on the screen where a shot landed."""
    x: float
    y: float
    radius: float = 6.0
    color: tuple = (100, 100, 100)  # Gray spot


@dataclass
class FloatingText:
    """A score pop-up that rises and fades (e.g., '+10')."""
    x: float
    y: float
    text: str
    color: tuple
    life: int
    max_life: int

    @property
    def opacity(self):
        return max(0.0, self.life / self.max_life)

    def update(self):
        self.y -= 1.5               # Float upward
        self.life -= 1


def create_particle_burst(x, y, count=12, lifetime=20):
    """Spawn a burst of particles at (x, y) for a hit effect."""
    particles = []
    for _ in range(count):
        angle = random.uniform(0, 2 * math.pi)
        speed = random.uniform(2.0, 7.0)
        p = Particle(
            x=x, y=y,
            vx=math.cos(angle) * speed,
            vy=math.sin(angle) * speed - 2.0,  # Slight upward bias
            life=lifetime,
            max_life=lifetime,
            color=(
                random.randint(200, 255),
                random.randint(100, 255),
                random.randint(0, 80),
            ),
            radius=random.uniform(2.0, 5.0),
        )
        particles.append(p)
    return particles
