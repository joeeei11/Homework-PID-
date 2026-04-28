from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

import numpy as np


@dataclass
class FurnaceConfig:
    ambient_temp: float = 25.0
    max_temp: float = 200.0
    max_heater_rise: float = 210.0
    tau: float = 58.0
    dead_time_steps: int = 3
    process_noise_std: float = 0.03
    cooling_loss: float = 0.0


@dataclass
class Furnace:
    """First-order furnace model with actuator delay and bounded temperature."""

    config: FurnaceConfig = field(default_factory=FurnaceConfig)
    temperature: float = 25.0
    rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng(7))

    def __post_init__(self) -> None:
        self._delay = [0.0 for _ in range(max(0, self.config.dead_time_steps))]

    def reset(self, temperature: float | None = None) -> float:
        self.temperature = self.config.ambient_temp if temperature is None else float(temperature)
        self.temperature = float(np.clip(self.temperature, 0.0, self.config.max_temp))
        self._delay = [0.0 for _ in range(max(0, self.config.dead_time_steps))]
        return self.temperature

    def step(self, heater: float, dt: float = 1.0, disturbance: float = 0.0) -> float:
        heater = float(np.clip(heater, 0.0, 1.0))
        if self._delay:
            self._delay.append(heater)
            delayed_heater = self._delay.pop(0)
        else:
            delayed_heater = heater

        cfg = self.config
        equilibrium = cfg.ambient_temp + cfg.max_heater_rise * delayed_heater
        loss = cfg.cooling_loss * max(0.0, self.temperature - cfg.ambient_temp)
        noise = self.rng.normal(0.0, cfg.process_noise_std)
        d_temp = (equilibrium - self.temperature - loss + disturbance) * (dt / cfg.tau)
        self.temperature = float(np.clip(self.temperature + d_temp + noise, 0.0, cfg.max_temp))
        return self.temperature


def setpoint_profile(steps: int) -> np.ndarray:
    """Temperature command in the 0-200 C range."""

    anchors: Iterable[tuple[int, float]] = (
        (0, 35.0),
        (70, 120.0),
        (170, 165.0),
        (280, 90.0),
        (380, 180.0),
        (500, 140.0),
    )
    profile = np.zeros(steps, dtype=np.float32)
    last_i, last_v = 0, 35.0
    for i, value in anchors:
        i = min(i, steps)
        if i > last_i:
            profile[last_i:i] = last_v
        last_i, last_v = i, value
    if last_i < steps:
        profile[last_i:] = last_v
    return profile


def random_setpoint_profile(steps: int, rng: np.random.Generator) -> np.ndarray:
    profile = np.zeros(steps, dtype=np.float32)
    value = float(rng.uniform(45.0, 175.0))
    i = 0
    while i < steps:
        duration = int(rng.integers(45, 120))
        next_i = min(steps, i + duration)
        profile[i:next_i] = value
        value = float(rng.uniform(35.0, 190.0))
        i = next_i
    return profile
