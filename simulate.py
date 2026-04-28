from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from src.furnace import setpoint_profile
from src.neuro_fuzzy import NeuroFuzzyPID
from src.simulation import simulate


def run(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model = NeuroFuzzyPID()
    model_path = out_dir / "neuro_fuzzy_pid.pt"
    if model_path.exists():
        model.load_state_dict(torch.load(model_path, map_location="cpu"))
    else:
        print("warning: trained model not found, using expert-initialized neuro-fuzzy parameters")

    sp = setpoint_profile(args.steps)
    results = {
        "PID": simulate(sp, "pid", seed=args.seed),
        "Fuzzy-PID": simulate(sp, "fuzzy", seed=args.seed),
        "Neuro-Fuzzy-PID": simulate(sp, "neuro", model=model, seed=args.seed),
    }

    _save_metrics(results, out_dir / "metrics.csv")
    _plot_tracking(results, out_dir / "temperature_tracking.png")
    _plot_control(results, out_dir / "control_signal.png")
    _plot_gains(results["Neuro-Fuzzy-PID"], out_dir / "learned_pid_gains.png")
    print_metrics(results)
    print(f"figures saved to: {out_dir.resolve()}")


def _save_metrics(results: dict[str, dict[str, np.ndarray | float]], path: Path) -> None:
    rows = ["controller,MAE,RMSE,Overshoot,Energy,SettlingTime"]
    for name, metrics in results.items():
        rows.append(
            f"{name},{metrics['MAE']:.4f},{metrics['RMSE']:.4f},"
            f"{metrics['Overshoot']:.4f},{metrics['Energy']:.4f},{metrics['SettlingTime']:.0f}"
        )
    path.write_text("\n".join(rows), encoding="utf-8")


def _plot_tracking(results: dict[str, dict[str, np.ndarray | float]], path: Path) -> None:
    plt.figure(figsize=(11, 5.6), dpi=140)
    first = next(iter(results.values()))
    t = np.arange(len(first["setpoint"]))
    plt.plot(t, first["setpoint"], "k--", linewidth=1.7, label="Setpoint")
    palette = {"PID": "#4C78A8", "Fuzzy-PID": "#F58518", "Neuro-Fuzzy-PID": "#54A24B"}
    for name, metrics in results.items():
        plt.plot(t, metrics["temperature"], linewidth=1.5, label=name, color=palette[name])
    plt.ylim(0, 205)
    plt.xlabel("Time step")
    plt.ylabel("Temperature (C)")
    plt.title("Furnace Temperature Control: 0-200 C")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def _plot_control(results: dict[str, dict[str, np.ndarray | float]], path: Path) -> None:
    plt.figure(figsize=(11, 4.8), dpi=140)
    t = np.arange(len(next(iter(results.values()))["control"]))
    for name, metrics in results.items():
        plt.plot(t, metrics["control"], linewidth=1.35, label=name)
    plt.ylim(-0.03, 1.03)
    plt.xlabel("Time step")
    plt.ylabel("Heater command")
    plt.title("Controller Output")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def _plot_gains(metrics: dict[str, np.ndarray | float], path: Path) -> None:
    plt.figure(figsize=(11, 4.8), dpi=140)
    t = np.arange(len(metrics["kp"]))
    plt.plot(t, metrics["kp"], label="Kp")
    plt.plot(t, metrics["ki"] * 100.0, label="Ki x100")
    plt.plot(t, metrics["kd"], label="Kd")
    plt.xlabel("Time step")
    plt.ylabel("Gain value")
    plt.title("Learned Neuro-Fuzzy PID Gain Schedule")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def print_metrics(results: dict[str, dict[str, np.ndarray | float]]) -> None:
    print("controller           MAE     RMSE    Overshoot  Energy  Settling")
    for name, metrics in results.items():
        print(
            f"{name:<18} {metrics['MAE']:>6.3f}  {metrics['RMSE']:>7.3f}  "
            f"{metrics['Overshoot']:>9.3f}  {metrics['Energy']:>6.1f}  {metrics['SettlingTime']:>8.0f}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare PID, fuzzy PID and neuro-fuzzy PID controllers.")
    parser.add_argument("--steps", type=int, default=560)
    parser.add_argument("--seed", type=int, default=24)
    parser.add_argument("--out-dir", default="results")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
