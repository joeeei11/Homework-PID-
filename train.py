from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.controllers import ExpertFuzzyPID
from src.furnace import Furnace, random_setpoint_profile
from src.neuro_fuzzy import NeuroFuzzyPID


def build_dataset(samples: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    expert = ExpertFuzzyPID()
    grid_e = rng.uniform(-200.0, 200.0, size=samples)
    grid_de = rng.uniform(-80.0, 80.0, size=samples)
    features = [[e, de] for e, de in zip(grid_e, grid_de)]
    labels = [expert.gains(e, de) for e, de in features]

    # Add state pairs collected from simulated furnace trajectories.
    furnace = Furnace(rng=np.random.default_rng(seed + 13))
    for _ in range(18):
        furnace.reset(float(rng.uniform(20.0, 80.0)))
        setpoints = random_setpoint_profile(260, rng)
        prev_error = 0.0
        for sp in setpoints:
            error = float(sp - furnace.temperature)
            d_error = error - prev_error
            gains = expert.gains(error, d_error)
            pseudo_heater = np.clip(gains.kp * error + gains.kd * d_error, 0.0, 1.0)
            furnace.step(float(pseudo_heater))
            features.append([error, d_error])
            labels.append(gains)
            prev_error = error

    x = np.array(features, dtype=np.float32)
    y = np.array([[g.kp, g.ki, g.kd] for g in labels], dtype=np.float32)
    return x, y


def train(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    out_dir = Path(args.out_dir)
    data_dir = Path(args.data_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    x, y = build_dataset(args.samples, args.seed)
    np.savez(data_dir / "synthetic_furnace_training_data.npz", x=x, y=y)

    dataset = TensorDataset(torch.from_numpy(x), torch.from_numpy(y))
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)
    model = NeuroFuzzyPID(init_from_expert=args.init_expert)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)
    scale = torch.tensor([0.04, 0.0025, 0.16], dtype=torch.float32)

    best_loss = float("inf")
    loss_history: list[float] = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for batch_x, batch_y in loader:
            pred = model(batch_x)
            loss = torch.mean(((pred - batch_y) / scale) ** 2)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(batch_x)
        mean_loss = total_loss / len(dataset)
        loss_history.append(mean_loss)
        if mean_loss < best_loss:
            best_loss = mean_loss
            torch.save(model.state_dict(), out_dir / "neuro_fuzzy_pid.pt")
        if epoch == 1 or epoch % 20 == 0 or epoch == args.epochs:
            print(f"epoch={epoch:03d} loss={mean_loss:.6f}")

    model.load_state_dict(torch.load(out_dir / "neuro_fuzzy_pid.pt", map_location="cpu"))
    tables = model.learned_rule_tables()
    for name, table in tables.items():
        np.savetxt(out_dir / f"learned_{name}_rules.csv", table, delimiter=",", fmt="%.8f")
    centers = {
        "e_centers": model.e_centers.detach().numpy(),
        "de_centers": model.de_centers.detach().numpy(),
        "e_sigma": torch.nn.functional.softplus(model.log_e_sigma).detach().numpy(),
        "de_sigma": torch.nn.functional.softplus(model.log_de_sigma).detach().numpy(),
    }
    np.savez(out_dir / "learned_memberships.npz", **centers)
    np.savetxt(out_dir / "training_loss.csv", np.array(loss_history), delimiter=",", fmt="%.10f")
    _plot_training_loss(loss_history, out_dir / "training_loss.png")
    _plot_memberships(centers, out_dir / "learned_memberships.png")
    _plot_rule_heatmaps(tables, out_dir / "learned_rule_heatmaps.png")
    print(f"best_loss={best_loss:.6f}")
    print(f"saved={out_dir / 'neuro_fuzzy_pid.pt'}")


def _gaussian(x: np.ndarray, center: float, sigma: float) -> np.ndarray:
    return np.exp(-0.5 * ((x - center) / max(sigma, 1e-5)) ** 2)


def _plot_training_loss(loss_history: list[float], path: Path) -> None:
    plt.figure(figsize=(9.2, 4.8), dpi=140)
    plt.plot(np.arange(1, len(loss_history) + 1), loss_history, color="#4C78A8", linewidth=1.8)
    plt.yscale("log")
    plt.xlabel("Epoch")
    plt.ylabel("MSE loss (log scale)")
    plt.title("Neuro-Fuzzy PID Training Loss")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def _plot_memberships(centers: dict[str, np.ndarray], path: Path) -> None:
    labels = ["NB", "NM", "NS", "ZO", "PS", "PM", "PB"]
    x = np.linspace(-1.2, 1.2, 320)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.7), dpi=140, sharey=True)
    for ax, prefix, title in [
        (axes[0], "e", "Error Memberships"),
        (axes[1], "de", "Error-Change Memberships"),
    ]:
        for label, center, sigma in zip(labels, centers[f"{prefix}_centers"], centers[f"{prefix}_sigma"]):
            ax.plot(x, _gaussian(x, center, sigma), linewidth=1.35, label=label)
        ax.set_title(title)
        ax.set_xlabel("Normalized value")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Membership degree")
    axes[1].legend(ncol=4, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.13))
    plt.tight_layout()
    plt.savefig(path, bbox_inches="tight")
    plt.close()


def _plot_rule_heatmaps(tables: dict[str, np.ndarray], path: Path) -> None:
    labels = ["NB", "NM", "NS", "ZO", "PS", "PM", "PB"]
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.3), dpi=140)
    for ax, (name, table) in zip(axes, tables.items()):
        image = ax.imshow(table, cmap="RdYlBu_r", aspect="auto")
        ax.set_title(f"Learned {name} Rules")
        ax.set_xticks(range(7), labels)
        ax.set_yticks(range(7), labels)
        ax.set_xlabel("de")
        ax.set_ylabel("e")
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a neuro-fuzzy PID controller.")
    parser.add_argument("--samples", type=int, default=6000)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=0.006)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", default="results")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--init-expert", action="store_true", help="start from expert rules instead of learning rules from scratch")
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
