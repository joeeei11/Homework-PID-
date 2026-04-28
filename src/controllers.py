from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class PIDGains:
    kp: float = 0.018
    ki: float = 0.00055
    kd: float = 0.055


class PIDController:
    def __init__(
        self,
        gains: PIDGains | None = None,
        output_limits: tuple[float, float] = (0.0, 1.0),
        integral_limits: tuple[float, float] = (-260.0, 260.0),
    ) -> None:
        self.gains = gains or PIDGains()
        self.output_limits = output_limits
        self.integral_limits = integral_limits
        self.integral = 0.0
        self.prev_error = 0.0

    def reset(self) -> None:
        self.integral = 0.0
        self.prev_error = 0.0

    def update(self, error: float, dt: float = 1.0, gains: PIDGains | None = None) -> float:
        gains = gains or self.gains
        derivative = (error - self.prev_error) / max(dt, 1e-6)
        self.integral = float(
            np.clip(self.integral + error * dt, self.integral_limits[0], self.integral_limits[1])
        )
        output = gains.kp * error + gains.ki * self.integral + gains.kd * derivative
        clipped = float(np.clip(output, self.output_limits[0], self.output_limits[1]))
        if output != clipped:
            self.integral -= 0.22 * error * dt
        self.prev_error = float(error)
        return clipped


class ExpertFuzzyPID:
    """Mamdani-style fuzzy tuner that returns PID gain corrections."""

    labels = ("NB", "NM", "NS", "ZO", "PS", "PM", "PB")

    def __init__(self, base_gains: PIDGains | None = None) -> None:
        self.base = base_gains or PIDGains()
        self.e_centers = np.linspace(-1.0, 1.0, 7)
        self.de_centers = np.linspace(-1.0, 1.0, 7)
        self.sigma = 0.34
        self.rule_kp, self.rule_ki, self.rule_kd = self._make_rule_tables()

    def gains(self, error: float, d_error: float) -> PIDGains:
        e = np.clip(error / 200.0, -1.0, 1.0)
        de = np.clip(d_error / 80.0, -1.0, 1.0)
        weights = self._weights(e, de)
        dk = np.array(
            [
                np.sum(weights * self.rule_kp),
                np.sum(weights * self.rule_ki),
                np.sum(weights * self.rule_kd),
            ]
        )
        return PIDGains(
            kp=float(np.clip(self.base.kp + dk[0], 0.002, 0.06)),
            ki=float(np.clip(self.base.ki + dk[1], 0.00005, 0.0030)),
            kd=float(np.clip(self.base.kd + dk[2], 0.005, 0.18)),
        )

    def _weights(self, e: float, de: float) -> np.ndarray:
        mu_e = np.exp(-0.5 * ((e - self.e_centers) / self.sigma) ** 2)
        mu_de = np.exp(-0.5 * ((de - self.de_centers) / self.sigma) ** 2)
        weights = np.outer(mu_e, mu_de)
        return weights / (np.sum(weights) + 1e-12)

    def _make_rule_tables(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        kp = np.zeros((7, 7), dtype=np.float32)
        ki = np.zeros((7, 7), dtype=np.float32)
        kd = np.zeros((7, 7), dtype=np.float32)
        for i, e_level in enumerate(np.linspace(-1.0, 1.0, 7)):
            for j, de_level in enumerate(np.linspace(-1.0, 1.0, 7)):
                abs_e = abs(e_level)
                abs_de = abs(de_level)
                kp[i, j] = 0.025 * abs_e + 0.008 * abs_de
                ki[i, j] = 0.00115 * (1.0 - abs_e) * (1.0 - 0.35 * abs_de)
                kd[i, j] = 0.092 * abs_de + 0.018 * abs_e
                if e_level * de_level < -0.1:
                    kp[i, j] *= 0.72
                    kd[i, j] *= 1.18
                if abs_e < 0.17:
                    ki[i, j] *= 1.25
                    kp[i, j] *= 0.48
        return kp, ki, kd
