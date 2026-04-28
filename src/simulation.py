from __future__ import annotations

from typing import Callable

import numpy as np

from .controllers import ExpertFuzzyPID, PIDController
from .furnace import Furnace, FurnaceConfig
from .neuro_fuzzy import NeuroFuzzyPID


def simulate(
    setpoints: np.ndarray,
    controller_type: str,
    model: NeuroFuzzyPID | None = None,
    seed: int = 8,
) -> dict[str, np.ndarray | float]:
    furnace = Furnace(FurnaceConfig(), rng=np.random.default_rng(seed))
    furnace.reset(float(np.clip(setpoints[0] - 15.0, 20.0, 80.0)))
    pid = PIDController()
    expert = ExpertFuzzyPID()
    temps, controls, kp_hist, ki_hist, kd_hist, errors = [], [], [], [], [], []
    prev_error = 0.0

    for t, sp in enumerate(setpoints):
        error = float(sp - furnace.temperature)
        d_error = error - prev_error
        if controller_type == "pid":
            gains = pid.gains
        elif controller_type == "fuzzy":
            gains = expert.gains(error, d_error)
        elif controller_type == "neuro":
            if model is None:
                raise ValueError("Neuro-fuzzy simulation needs a trained model.")
            gains = model.predict_gains(error, d_error)
        else:
            raise ValueError(f"Unknown controller type: {controller_type}")

        control = pid.update(error, gains=gains)
        disturbance = _disturbance(t)
        temp = furnace.step(control, disturbance=disturbance)

        temps.append(temp)
        controls.append(control)
        kp_hist.append(gains.kp)
        ki_hist.append(gains.ki)
        kd_hist.append(gains.kd)
        errors.append(error)
        prev_error = error

    metrics = control_metrics(setpoints, np.array(temps), np.array(controls))
    metrics.update(
        {
            "setpoint": setpoints,
            "temperature": np.array(temps),
            "control": np.array(controls),
            "kp": np.array(kp_hist),
            "ki": np.array(ki_hist),
            "kd": np.array(kd_hist),
            "error": np.array(errors),
        }
    )
    return metrics


def control_metrics(setpoint: np.ndarray, temperature: np.ndarray, control: np.ndarray) -> dict[str, float]:
    error = setpoint - temperature
    mae = float(np.mean(np.abs(error)))
    rmse = float(np.sqrt(np.mean(error**2)))
    overshoot = float(np.max(np.maximum(temperature - setpoint, 0.0)))
    energy = float(np.sum(control))
    settling = _settling_time(error, tolerance=2.0)
    return {"MAE": mae, "RMSE": rmse, "Overshoot": overshoot, "Energy": energy, "SettlingTime": settling}


def _disturbance(t: int) -> float:
    if 230 <= t <= 290:
        return -18.0
    if 420 <= t <= 455:
        return 12.0
    return 0.0


def _settling_time(error: np.ndarray, tolerance: float) -> float:
    for i in range(len(error)):
        if np.all(np.abs(error[i:]) <= tolerance):
            return float(i)
    return float(len(error))


ControllerFactory = Callable[[float, float], tuple[float, float, float]]
