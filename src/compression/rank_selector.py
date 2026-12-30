"""Seleção adaptativa de ranks dada uma meta de redução de parâmetros.

Estratégia:
  1. Custo fatorizado de uma matriz (out x in) com rank r:
         c(r) = r * (out + in * share_factor)
     ``share_factor`` < 1 quando a matriz V é compartilhada entre experts
     (o custo de in*r é pago uma vez por cluster).
  2. Rank proposto: r_m(α) = clip(round(α * base_m * w_m), min_rank, max_rank_m)
     onde base_m = min(out, in), w_m = peso de sensibilidade da camada.
  3. Busca binária em α para atingir o orçamento de parâmetros.

Matrizes cujo rank selecionado atinge o rank máximo são mantidas intactas
(``selective_decomposition``): não há ganho em decompor.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from src.discovery.model_inspector import MoEModelSpec, MatrixSpec, iter_matrices


@dataclass
class RankPlan:
    target_reduction: float
    ranks: dict[str, int] = field(default_factory=dict)       # spec key -> rank
    full_rank: dict[str, int] = field(default_factory=dict)
    skipped: list[str] = field(default_factory=list)          # mantidas intactas
    original_expert_params: int = 0
    estimated_compressed_params: int = 0
    achieved_reduction: float = 0.0
    reachable: bool = True
    alpha: float = 0.0

    def to_dict(self) -> dict:
        return {
            "target_reduction": self.target_reduction,
            "achieved_reduction": self.achieved_reduction,
            "reachable": self.reachable,
            "alpha": self.alpha,
            "original_expert_params": self.original_expert_params,
            "estimated_compressed_params": self.estimated_compressed_params,
            "ranks": self.ranks,
            "skipped": self.skipped,
        }


def share_factor_for_layer(num_experts: int, share_v: bool, top_k_u: int) -> float:
    if not share_v or num_experts <= 1:
        return 1.0
    clusters = max(1, min(int(top_k_u), int(num_experts)))
    # custo total de V: clusters * in * r  vs  E * in * r
    return clusters / float(num_experts)


def matrix_cost(m: MatrixSpec, rank: int, share_factor: float) -> int:
    return int(round(rank * (m.out_features + m.in_features * share_factor)))


def _ranks_for_alpha(spec: MoEModelSpec, alpha: float, min_rank: int, max_rank: int,
                     layer_weights: dict[int, float], share_factors: dict[int, float],
                     allowed_layers: set[int] | None) -> tuple[dict[str, int], dict[str, int]]:
    ranks: dict[str, int] = {}
    full: dict[str, int] = {}
    for m in iter_matrices(spec, allowed_layers):
        if allowed_layers is not None and m.layer not in allowed_layers:
            continue
        rmax = min(m.out_features, m.in_features, max_rank)
        # posto máximo VERDADEIRO (sem cap) — só se pula decomposição quando
        # o rank escolhido atinge o posto completo da matriz
        full[m.key] = min(m.out_features, m.in_features)
        w = layer_weights.get(m.layer, 1.0)
        r = int(round(alpha * rmax * w))
        r = max(min_rank, min(max_rank, r))
        r = min(r, rmax)
        ranks[m.key] = r
    return ranks, full


def _total_cost(spec: MoEModelSpec, ranks: dict[str, int], share_factors: dict[int, float],
                skipped: set[str] | None = None) -> int:
    total = 0
    for l in spec.layers:
        for m in l.matrices:
            if m.key not in ranks:
                continue
            if skipped and m.key in skipped:
                total += m.out_features * m.in_features
            else:
                total += matrix_cost(m, ranks[m.key], share_factors.get(m.layer, 1.0))
    return total


def plan_ranks(
    spec: MoEModelSpec,
    target_reduction: float,
    min_rank: int = 32,
    max_rank: int = 512,
    layer_weights: dict[int, float] | None = None,
    share_v: bool = True,
    top_k_u: int = 2,
    selective_decomposition: bool = True,
    layers: list[int] | None = None,
) -> RankPlan:
    """Calcula ranks por matriz para atingir ``target_reduction``.

    ``target_reduction`` é a fração de parâmetros dos experts removida
    (0.20 = reduzir 20% dos parâmetros das matrizes dos experts).
    """
    layer_weights = layer_weights or {}
    allowed = set(layers) if layers is not None else None

    # parâmetros originais e fator de compartilhamento por camada
    share_factors: dict[int, float] = {}
    orig = 0
    max_possible_saving = 0
    for l in spec.layers:
        if allowed is not None and l.layer not in allowed:
            continue
        sf = share_factor_for_layer(l.num_experts, share_v, top_k_u)
        share_factors[l.layer] = sf
        for m in l.matrices:
            orig += m.out_features * m.in_features
            rmax = min(m.out_features, m.in_features, max_rank)
            saved = m.out_features * m.in_features - matrix_cost(m, rmax, sf)
            max_possible_saving += max(0, saved)

    target_reduction = float(target_reduction)
    target_compressed = int(round(orig * (1.0 - target_reduction)))

    plan = RankPlan(target_reduction=target_reduction,
                    original_expert_params=orig)

    if orig == 0:
        plan.reachable = False
        return plan

    # caso trivial: sem compressão
    if target_reduction <= 0:
        ranks, full = _ranks_for_alpha(spec, 10.0, min_rank, max_rank, layer_weights,
                                       share_factors, allowed)
        plan.ranks = ranks
        plan.full_rank = full
        plan.skipped = list(ranks.keys())
        plan.estimated_compressed_params = orig
        plan.achieved_reduction = 0.0
        return plan

    # busca binária em alpha (monotônico no custo)
    lo, hi = 0.0, 4.0
    best_ranks, best_full, best_cost = None, None, None
    for _ in range(40):
        mid = (lo + hi) / 2
        ranks, full = _ranks_for_alpha(spec, mid, min_rank, max_rank, layer_weights,
                                       share_factors, allowed)
        skipped = {k for k, r in ranks.items() if selective_decomposition and r >= full[k]}
        cost = _total_cost(spec, ranks, share_factors, skipped)
        if cost > target_compressed:
            hi = mid
        else:
            lo = mid
        best_ranks, best_full = ranks, full
        best_cost = cost

    ranks = best_ranks
    full = best_full
    # define skipped (matrizes mantidas intactas) e custo final
    skipped: set[str] = set()
    if selective_decomposition:
        skipped = {k for k, r in ranks.items() if r >= full[k]}
    cost = _total_cost(spec, ranks, share_factors, skipped)
    plan.ranks = ranks
    plan.full_rank = full
    plan.skipped = sorted(skipped)
    plan.alpha = lo
    plan.estimated_compressed_params = cost
    plan.achieved_reduction = 1.0 - (cost / orig)
    plan.reachable = plan.achieved_reduction + 1e-6 >= target_reduction
    return plan
