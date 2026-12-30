"""Sensibilidade por camada/expert: S_L = sum_i f_i * p_i * a_i.

  f_i : frequência de utilização do expert (router stats)
  p_i : rank principal normalizado (spectrum dos valores singulares do peso)
  a_i : proporção de ativações outliers (activation stats)

O p_i é calculado via *stable rank*: (sum s^2)^2 / (sum s^4), normalizado
pela dimensão máxima da matriz. Valores altos = espectro mais "plano" =
mais sensível a truncamento agressivo.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch

from src.calibration.activation_collector import ActivationCollector
from src.calibration.expert_router_stats import RouterStats
from src.discovery.model_inspector import MoEModelSpec, get_expert_weight


@dataclass
class ExpertSensitivity:
    layer: int
    expert: int
    frequency: float
    principal_rank: float
    outlier_ratio: float
    score: float


@dataclass
class SensitivityReport:
    experts: list[ExpertSensitivity] = field(default_factory=list)
    layer_scores: dict[int, float] = field(default_factory=dict)
    layer_weights: dict[int, float] = field(default_factory=dict)  # normalizado, média 1

    def to_dict(self) -> dict:
        return {
            "experts": [e.__dict__ for e in self.experts],
            "layer_scores": self.layer_scores,
            "layer_weights": self.layer_weights,
        }


def weighted_spectrum_stats(W: torch.Tensor) -> tuple[float, torch.Tensor]:
    """Retorna (stable_rank_normalizado, valores_singulares)."""
    W32 = W.detach().to(torch.float32)
    try:
        s = torch.linalg.svdvals(W32)
    except RuntimeError:
        s = torch.linalg.svdvals(W32.to(torch.float64)).float()
    s2 = s.double().square()
    denom = float((s2 * s2).sum()) + 1e-30
    stable = float(s2.sum().square() / denom)
    rank_norm = stable / float(min(W32.shape))
    return rank_norm, s


def compute_sensitivity(
    model: torch.nn.Module,
    spec: MoEModelSpec,
    router_stats: RouterStats,
    activation_collector: ActivationCollector | None = None,
    rank_power: float = 1.0,
    max_experts_per_layer: int = 4,
    seed: int = 42,
    layers: list[int] | None = None,
) -> SensitivityReport:
    """Calcula sensibilidade por expert e por camada.

    ``max_experts_per_layer`` limita quantos experts por camada têm SVD
    completo calculado (amostragem determinística); os demais usam a média
    da camada. Use <= 0 para calcular todos.
    """
    report = SensitivityReport()
    allowed = set(layers) if layers is not None else None
    gen = torch.Generator().manual_seed(seed)

    for ls in spec.layers:
        if allowed is not None and ls.layer not in allowed:
            continue
        E = ls.num_experts
        freq = router_stats.frequencies(ls.layer) if ls.layer in router_stats.counts \
            else torch.full((E,), 1.0 / max(E, 1), dtype=torch.float64)

        # agrupa matrizes por expert
        mats_by_expert: dict[int, list] = {e: [] for e in range(E)}
        for m in ls.matrices:
            mats_by_expert.setdefault(m.expert, []).append(m)

        sample_experts = list(range(E))
        if max_experts_per_layer and max_experts_per_layer > 0 and E > max_experts_per_layer:
            perm = torch.randperm(E, generator=gen)[:max_experts_per_layer].tolist()
            sample_experts = sorted(perm)
        sample_set = set(sample_experts)

        ranks: dict[int, float] = {}
        for e in sample_experts:
            proj_ranks = []
            for m in mats_by_expert.get(e, []):
                W = get_expert_weight(model, m)
                rn, _ = weighted_spectrum_stats(W)
                proj_ranks.append(rn)
            ranks[e] = sum(proj_ranks) / max(len(proj_ranks), 1)
        mean_rank = sum(ranks.values()) / max(len(ranks), 1)
        for e in range(E):
            ranks.setdefault(e, mean_rank)

        def outlier_for(e: int) -> float:
            if activation_collector is None:
                return 0.0
            vals = [st.outlier_ratio for (l, _p, ee), st in activation_collector.stats.items()
                    if l == ls.layer and ee == e]
            return sum(vals) / max(len(vals), 1)

        layer_total = 0.0
        for e in range(E):
            f = float(freq[e])
            p = float(ranks[e])
            a = float(outlier_for(e))
            # a_i pode ser 0 se não há outliers; usa piso para não anular o score
            score = f * p * max(a, 1e-6)
            layer_total += score
            report.experts.append(ExpertSensitivity(
                layer=ls.layer, expert=e, frequency=f,
                principal_rank=p, outlier_ratio=a, score=score,
            ))
        report.layer_scores[ls.layer] = layer_total

    # normaliza pesos das camadas para média 1
    if report.layer_scores:
        vals = list(report.layer_scores.values())
        mean = sum(vals) / len(vals)
        for l, s in report.layer_scores.items():
            w = (s / mean) if mean > 0 else 1.0
            report.layer_weights[l] = w ** rank_power
    return report
