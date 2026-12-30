"""Importance Estimator: Fisher empírico (diagonal) e ablation de experts.

Uso típico (CPU, modelos grandes):
  * Fisher: limitar ``max_samples``; o gradiente é acumulado por expert como
    escalar (norma² do gradiente), sem guardar tensores extras.
  * Ablation: limitar ``layers``/``experts``; mede Δloss ao zerar os pesos de
    um expert (contribuição nula) e restaurar em seguida.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch

from src.calibration.expert_router_stats import RouterStats
from src.discovery.model_inspector import MoEModelSpec, get_expert_weight


@dataclass
class ImportanceReport:
    fisher: dict[int, list[float]] = field(default_factory=dict)       # layer -> [E]
    ablation: dict[int, dict[int, float]] = field(default_factory=dict)  # layer -> e -> Δloss
    combined: dict[int, list[float]] = field(default_factory=dict)     # layer -> [E] normalizado
    meta: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "fisher": {str(k): v for k, v in self.fisher.items()},
            "ablation": {str(k): {str(e): d for e, d in v.items()}
                         for k, v in self.ablation.items()},
            "combined": {str(k): v for k, v in self.combined.items()},
            "meta": self.meta,
        }


def empirical_fisher_scores(model, spec: MoEModelSpec, samples: list[dict],
                            device: str = "cpu", max_samples: int | None = None,
                            layers: list[int] | None = None) -> dict[int, list[float]]:
    """Fisher diagonal aproximado por expert: soma de (grad W_e)^2."""
    allowed = set(layers) if layers is not None else None
    use = samples if max_samples is None else samples[:max_samples]
    scores: dict[int, torch.Tensor] = {}
    for ls in spec.layers:
        if allowed is not None and ls.layer not in allowed:
            continue
        scores[ls.layer] = torch.zeros(ls.num_experts, dtype=torch.float64)

    model.train()  # habilita grads; dropout deve ser 0 nos modelos alvo
    was_grad = {p: p.requires_grad for p in model.parameters()}
    for p in model.parameters():
        p.requires_grad_(True)
    for s in use:
        model.zero_grad(set_to_none=True)
        ids = s["input_ids"].to(device)
        out = model(input_ids=ids, labels=ids, use_cache=False)
        out.loss.backward()
        for ls in spec.layers:
            if ls.layer not in scores or ls.layer not in {l.layer for l in spec.layers}:
                continue
            if allowed is not None and ls.layer not in allowed:
                continue
            acc = scores[ls.layer]
            for m in ls.matrices:
                W = get_expert_weight(model, m)
                if W.grad is not None:
                    acc[m.expert] += float(W.grad.detach().float().square().sum())
        model.zero_grad(set_to_none=True)
    for p, flag in was_grad.items():
        p.requires_grad_(flag)
    model.eval()
    return {l: v.tolist() for l, v in scores.items()}


@torch.no_grad()
def ablation_scores(model, spec: MoEModelSpec, samples: list[dict],
                    device: str = "cpu", layers: list[int] | None = None,
                    experts: dict[int, list[int]] | None = None) -> dict[int, dict[int, float]]:
    """Δloss ao zerar um expert (mantendo o router) e restaurar."""
    from src.evaluation.perplexity import compute_perplexity

    allowed = set(layers) if layers is not None else None

    def loss_on(picked: list[dict]) -> float:
        return compute_perplexity(model, picked, device=device)["loss"]

    out: dict[int, dict[int, float]] = {}
    for ls in spec.layers:
        if allowed is not None and ls.layer not in allowed:
            continue
        e_list = experts.get(ls.layer) if experts else list(range(ls.num_experts))
        out[ls.layer] = {}
        for e in e_list:
            mats = [m for m in ls.matrices if m.expert == e]
            if not mats:
                continue
            backups = []
            # baseline sem o expert (usa mesma amostra)
            with torch.no_grad():
                Ws = []
                for m in mats:
                    W = get_expert_weight(model, m)
                    Ws.append(W.detach().clone())
                    W.zero_()
            try:
                ablated_loss = loss_on(samples)
            finally:
                with torch.no_grad():
                    for m, W in zip(mats, Ws):
                        get_expert_weight(model, m).copy_(W)
            base_loss = loss_on(samples)
            out[ls.layer][e] = float(ablated_loss - base_loss)
    return out


def combine_importance(report: ImportanceReport, num_experts_by_layer: dict[int, int],
                       fisher_weight: float = 0.6, ablation_weight: float = 0.4,
                       router_stats: RouterStats | None = None) -> None:
    """Combina Fisher e ablation (cada um normalizado por camada) em [0,1]."""
    for layer, E in num_experts_by_layer.items():
        f = torch.tensor(report.fisher.get(layer, [0.0] * E), dtype=torch.float64)
        if f.numel() != E:
            f = torch.zeros(E, dtype=torch.float64)
        f_norm = f / (f.max() + 1e-12) if f.max() > 0 else torch.zeros(E, dtype=torch.float64)
        a = torch.zeros(E, dtype=torch.float64)
        for e, val in report.ablation.get(layer, {}).items():
            if 0 <= e < E:
                a[e] = max(val, 0.0)
        a_norm = a / (a.max() + 1e-12) if a.max() > 0 else torch.zeros(E, dtype=torch.float64)
        comb = fisher_weight * f_norm + ablation_weight * a_norm
        if router_stats is not None and layer in router_stats.counts:
            fr = router_stats.frequencies(layer)[:E]
            comb = comb * (0.5 + 0.5 * fr / (fr.max() + 1e-12))
        report.combined[layer] = comb.tolist()
