from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from .controllers import ExpertFuzzyPID, PIDGains


@dataclass
class NeuroFuzzyConfig:
    error_scale: float = 200.0
    d_error_scale: float = 80.0
    gain_scales: tuple[float, float, float] = (0.04, 0.0025, 0.16)


class NeuroFuzzyPID(nn.Module):
    """Differentiable fuzzy rule layer.

    Inputs are error and error change. Learnable Gaussian membership centers,
    membership widths and rule consequents produce PID gain corrections.
    """

    def __init__(self, config: NeuroFuzzyConfig | None = None, init_from_expert: bool = False) -> None:
        super().__init__()
        self.config = config or NeuroFuzzyConfig()
        centers = torch.linspace(-1.0, 1.0, 7)
        self.e_centers = nn.Parameter(centers.clone())
        self.de_centers = nn.Parameter(centers.clone())
        self.log_e_sigma = nn.Parameter(torch.full((7,), np.log(0.34), dtype=torch.float32))
        self.log_de_sigma = nn.Parameter(torch.full((7,), np.log(0.34), dtype=torch.float32))
        self.rule_logits = nn.Parameter(0.02 * torch.randn(7, 7, 3))
        self.base = PIDGains()
        if init_from_expert:
            self._init_from_expert()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e = torch.clamp(x[:, 0:1] / self.config.error_scale, -1.2, 1.2)
        de = torch.clamp(x[:, 1:2] / self.config.d_error_scale, -1.2, 1.2)
        e_sigma = torch.nn.functional.softplus(self.log_e_sigma) + 1e-3
        de_sigma = torch.nn.functional.softplus(self.log_de_sigma) + 1e-3
        mu_e = torch.exp(-0.5 * ((e - self.e_centers) / e_sigma) ** 2)
        mu_de = torch.exp(-0.5 * ((de - self.de_centers) / de_sigma) ** 2)
        weights = mu_e[:, :, None] * mu_de[:, None, :]
        weights = weights / (weights.sum(dim=(1, 2), keepdim=True) + 1e-8)
        consequents = torch.tanh(self.rule_logits) * torch.tensor(
            self.config.gain_scales, dtype=x.dtype, device=x.device
        )
        delta = torch.sum(weights[:, :, :, None] * consequents[None, :, :, :], dim=(1, 2))
        base = torch.tensor([self.base.kp, self.base.ki, self.base.kd], dtype=x.dtype, device=x.device)
        gains = base + delta
        low = torch.tensor([0.002, 0.00005, 0.005], dtype=x.dtype, device=x.device)
        high = torch.tensor([0.06, 0.003, 0.18], dtype=x.dtype, device=x.device)
        return torch.max(torch.min(gains, high), low)

    @torch.no_grad()
    def predict_gains(self, error: float, d_error: float) -> PIDGains:
        self.eval()
        x = torch.tensor([[error, d_error]], dtype=torch.float32)
        kp, ki, kd = self(x).cpu().numpy()[0]
        return PIDGains(float(kp), float(ki), float(kd))

    def learned_rule_tables(self) -> dict[str, np.ndarray]:
        with torch.no_grad():
            consequents = torch.tanh(self.rule_logits).cpu().numpy()
            scales = np.array(self.config.gain_scales, dtype=np.float32)
            tables = consequents * scales
            return {"dKp": tables[:, :, 0], "dKi": tables[:, :, 1], "dKd": tables[:, :, 2]}

    @torch.no_grad()
    def _init_from_expert(self) -> None:
        expert = ExpertFuzzyPID(self.base)
        tables = np.stack([expert.rule_kp, expert.rule_ki, expert.rule_kd], axis=-1)
        scales = np.array(self.config.gain_scales, dtype=np.float32)
        normalized = np.clip(tables / scales, -0.95, 0.95)
        self.rule_logits.copy_(torch.tensor(np.arctanh(normalized), dtype=torch.float32))
