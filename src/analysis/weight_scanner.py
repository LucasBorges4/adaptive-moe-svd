"""Weight Scanner: estatísticas espectrais e de distribuição por matriz de expert.

Não remove nada — produz o mapa descritivo dos pesos para orientar as
decisões de compressão (magnitude, dispersão, esparsidade, posto efetivo).
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from src.compression.sensitivity import weighted_spectrum_stats
from src.discovery.model_inspector import MoEModelSpec, get_expert_weight


@dataclass
class WeightStats:
    layer: int
    proj: str
    expert: int
    out_features: int
    in_features: int
    numel: int
    abs_mean: float
    std: float
    rms: float
    max_abs: float
    sparsity: float              # fração |w| < 1e-3 * rms
    weight_outlier_ratio: float  # fração |w| > 5*std
    frobenius_norm: float
    stable_rank: float
    stable_rank_norm: float

    def to_dict(self) -> dict:
        return self.__dict__


@torch.no_grad()
def scan_expert_matrix(model, m) -> WeightStats:
    W = get_expert_weight(model, m).detach().float()
    rms = float(W.square().mean().sqrt()) + 1e-12
    std = float(W.std(unbiased=False)) + 1e-12
    stable, _ = weighted_spectrum_stats(W)
    return WeightStats(
        layer=m.layer, proj=m.proj, expert=m.expert,
        out_features=int(W.shape[0]), in_features=int(W.shape[1]),
        numel=int(W.numel()),
        abs_mean=float(W.abs().mean()),
        std=float(W.std(unbiased=False)),
        rms=rms,
        max_abs=float(W.abs().max()),
        sparsity=float((W.abs() < 1e-3 * rms).float().mean()),
        weight_outlier_ratio=float((W.abs() > 5.0 * std).float().mean()),
        frobenius_norm=float(W.norm()),
        stable_rank=stable * float(min(W.shape)),
        stable_rank_norm=stable,
    )


@torch.no_grad()
def scan_model(model, spec: MoEModelSpec, layers: list[int] | None = None,
               max_experts_per_layer: int = 4, seed: int = 42) -> dict:
    """Escaneia as matrizes dos experts (amostragem determinística por camada)."""
    gen = torch.Generator().manual_seed(seed)
    allowed = set(layers) if layers is not None else None
    matrices: dict[str, dict] = {}
    for ls in spec.layers:
        if allowed is not None and ls.layer not in allowed:
            continue
        for proj in sorted({m.proj for m in ls.matrices}):
            exps = sorted({m.expert for m in ls.matrices if m.proj == proj})
            if max_experts_per_layer and len(exps) > max_experts_per_layer:
                perm = torch.randperm(len(exps), generator=gen)[:max_experts_per_layer]
                exps = sorted(exps[int(i)] for i in perm)
            for e in exps:
                m = next(x for x in ls.matrices if x.proj == proj and x.expert == e)
                st = scan_expert_matrix(model, m)
                matrices[f"{ls.layer}|{proj}|{e}"] = st.to_dict()

    # resumo agregado
    summary = {"n_matrices": len(matrices)}
    if matrices:
        for fld in ("sparsity", "weight_outlier_ratio", "stable_rank_norm",
                    "abs_mean", "std"):
            vals = [v[fld] for v in matrices.values()]
            summary[f"{fld}_mean"] = sum(vals) / len(vals)
            summary[f"{fld}_min"] = min(vals)
            summary[f"{fld}_max"] = max(vals)
    return {"matrices": matrices, "summary": summary}
