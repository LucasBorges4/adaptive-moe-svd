"""REAP-like expert trimming: remove experts de baixa importância.

Importância por expert:
    score_i = (peso médio de gate_i) * ||W_i||_F  (produto das normas por projeção)
           normalizada pela frequência de roteamento.

Aplicação:
  * Layout fundido (OLMoE): fatia parâmetros 3D na dimensão 0 e a matriz do
    router nas linhas correspondentes; atualiza config.num_experts.
  * ModuleList (Mixtral-like): reconstrói a ModuleList e fatia o router Linear.

Mantém no mínimo ``min_experts`` experts por camada e nunca deixa top_k > E.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field

import torch
import torch.nn as nn

from src.calibration.expert_router_stats import RouterStats
from src.discovery.model_inspector import (
    MoEModelSpec, get_expert_weight, inspect_model, _is_fused, _FUSED_EXPERT_PROJS,
    _find_moe_blocks,
)


@dataclass
class TrimmingPlan:
    keep: dict[int, list[int]] = field(default_factory=dict)
    scores: dict[int, list[float]] = field(default_factory=dict)
    keep_ratio: float = 1.0

    def to_dict(self) -> dict:
        return {"keep_ratio": self.keep_ratio,
                "keep": {str(k): v for k, v in self.keep.items()},
                "scores": {str(k): v for k, v in self.scores.items()}}


def plan_trimming(model: nn.Module, spec: MoEModelSpec, router_stats: RouterStats,
                  keep_ratio: float = 0.75, min_experts: int = 2) -> TrimmingPlan:
    plan = TrimmingPlan(keep_ratio=keep_ratio)
    for ls in spec.layers:
        E = ls.num_experts
        n_keep = max(min_experts, int(round(E * keep_ratio)))
        n_keep = min(n_keep, E)
        if ls.layer in router_stats.counts:
            counts = router_stats.counts[ls.layer].to(torch.float64)
            wsum = router_stats.weight_sums[ls.layer].to(torch.float64)
            mean_w = wsum / counts.clamp_min(1.0)
        else:
            mean_w = torch.ones(E, dtype=torch.float64)
        # norma do peso por expert
        norms = torch.zeros(E, dtype=torch.float64)
        for e in range(E):
            mats = [m for m in ls.matrices if m.expert == e]
            prod = 1.0
            for m in mats:
                prod *= float(get_expert_weight(model, m).float().norm())
            norms[e] = prod
        if norms.max() > 0:
            norms = norms / norms.max()
        scores = mean_w * norms + 1e-12 * counts
        order = torch.argsort(scores, descending=True).tolist()
        keep = sorted(order[:n_keep])
        plan.keep[ls.layer] = keep
        plan.scores[ls.layer] = scores.tolist()
    return plan


def _slice_router(block: nn.Module, keep: list[int], device=None) -> None:
    """Fatia a saída do router (gate) para os experts mantidos."""
    gate = None
    for name in ("gate", "router"):
        if hasattr(block, name):
            gate = getattr(block, name)
            break
    if gate is None:
        raise RuntimeError(f"router não encontrado no bloco {type(block).__name__}")
    idx = torch.tensor(keep, dtype=torch.long)
    with torch.no_grad():
        if isinstance(gate, nn.Linear):
            gate.weight = nn.Parameter(gate.weight.data[idx].clone())
            if gate.bias is not None:
                gate.bias = nn.Parameter(gate.bias.data[idx].clone())
            gate.out_features = len(keep)
        elif hasattr(gate, "weight") and isinstance(gate.weight, nn.Parameter):
            # OlmoeTopKRouter e similares: weight [E, hidden]
            gate.weight = nn.Parameter(gate.weight.data[idx].clone())
        else:
            raise RuntimeError(f"tipo de router não suportado: {type(gate).__name__}")
    if hasattr(gate, "num_experts"):
        gate.num_experts = len(keep)
    if hasattr(gate, "top_k"):
        gate.top_k = min(int(gate.top_k), len(keep))


def _update_config(cfg, new_experts: int, new_top_k: int) -> None:
    for attr in ("num_experts", "num_local_experts"):
        if hasattr(cfg, attr):
            setattr(cfg, attr, new_experts)
    for attr in ("num_experts_per_tok", "top_k"):
        if hasattr(cfg, attr):
            setattr(cfg, attr, new_top_k)


def apply_trimming(model: nn.Module, spec: MoEModelSpec,
                   plan: TrimmingPlan) -> MoEModelSpec:
    """Aplica o plano de poda in-place e devolve o novo spec."""
    blocks = dict(_find_moe_blocks(model))
    for ls in spec.layers:
        if ls.layer not in plan.keep:
            continue
        keep = plan.keep[ls.layer]
        if len(keep) == ls.num_experts:
            continue
        block = model.get_submodule(ls.block_name)
        experts = block.get_submodule("experts")
        idx = torch.tensor(keep, dtype=torch.long)
        new_topk = min(ls.top_k or 1, len(keep))

        if _is_fused(experts):
            for pname, param in list(experts.named_parameters(recurse=False)):
                if pname in _FUSED_EXPERT_PROJS and param.dim() == 3:
                    with torch.no_grad():
                        new_data = param.data[idx].clone()
                    setattr(experts, pname, nn.Parameter(new_data))
            if hasattr(experts, "num_experts"):
                experts.num_experts = len(keep)
            _slice_router(block, keep)
            if hasattr(block, "top_k"):
                block.top_k = new_topk
        elif isinstance(experts, nn.ModuleList):
            new_list = nn.ModuleList([copy.deepcopy(experts[i]) for i in keep])
            block.experts = new_list
            _slice_router(block, keep)
            if hasattr(block, "top_k"):
                block.top_k = new_topk
        else:
            raise RuntimeError(f"layout de experts não suportado na camada {ls.layer}")

        ls.num_experts = len(keep)
        ls.top_k = new_topk
        ls.matrices = [m for m in ls.matrices if m.expert in set(keep)]
        # reindexa experts (0..k-1) na ordem original
        remap = {old: new for new, old in enumerate(keep)}
        for m in ls.matrices:
            m.expert = remap[m.expert]

    # atualiza config global
    if spec.layers:
        new_E = spec.layers[0].num_experts
        new_topk = spec.layers[0].top_k
        _update_config(model.config, new_E, new_topk)

    # reconstrói spec via inspeção para garantir consistência de chaves
    return inspect_model(model, model_id=spec.model_id)
