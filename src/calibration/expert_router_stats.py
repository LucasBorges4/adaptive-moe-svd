"""Estatísticas de roteamento (utilização, entropia, especialização por domínio)."""
from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn as nn

from src.discovery.model_inspector import MoEModelSpec, _layer_index_from_name


@dataclass
class RouterStats:
    """Contadores acumulados por camada."""
    # layer -> [E] contagem de seleções (top-k)
    counts: dict[int, torch.Tensor] = field(default_factory=dict)
    # layer -> [E] soma dos pesos de gate atribuídos
    weight_sums: dict[int, torch.Tensor] = field(default_factory=dict)
    # layer -> domínio -> [E] contagem (para informação mútua)
    domain_counts: dict[int, dict[str, torch.Tensor]] = field(default_factory=dict)
    total_tokens: dict[int, int] = field(default_factory=dict)

    def ensure(self, layer: int, num_experts: int) -> None:
        if layer not in self.counts:
            self.counts[layer] = torch.zeros(num_experts, dtype=torch.float64)
            self.weight_sums[layer] = torch.zeros(num_experts, dtype=torch.float64)
            self.total_tokens[layer] = 0

    def update(self, layer: int, num_experts: int, indices: torch.Tensor,
               weights: torch.Tensor | None, domain: str | None = None) -> None:
        self.ensure(layer, num_experts)
        idx = indices.reshape(-1).to(torch.long)
        counts = torch.bincount(idx, minlength=num_experts).to(torch.float64)
        self.counts[layer] += counts
        if weights is not None:
            w = weights.reshape(-1).to(torch.float64)
            self.weight_sums[layer] += torch.bincount(
                idx, weights=w, minlength=num_experts
            )
        self.total_tokens[layer] += int(idx.numel())
        if domain is not None:
            d = self.domain_counts.setdefault(layer, {})
            if domain not in d:
                d[domain] = torch.zeros(num_experts, dtype=torch.float64)
            d[domain] += counts

    # ---- métricas ----
    def frequencies(self, layer: int) -> torch.Tensor:
        c = self.counts[layer]
        s = c.sum()
        return c / s if s > 0 else torch.zeros_like(c)

    def routing_entropy(self, layer: int) -> float:
        """Entropia normalizada (0 = colapso, 1 = uniforme)."""
        p = self.frequencies(layer)
        e = float(-(p[p > 0] * p[p > 0].log()).sum())
        n = p.numel()
        return e / float(torch.log(torch.tensor(float(max(n, 2)))))

    def specialization_mi(self, layer: int) -> float:
        """Informação mútua I(E;D) em nats entre expert e domínio."""
        doms = self.domain_counts.get(layer, {})
        if len(doms) < 2:
            return 0.0
        # matriz E x D
        mat = torch.stack([doms[d] for d in doms], dim=1)
        total = mat.sum()
        if total <= 0:
            return 0.0
        p_ed = mat / total
        p_e = p_ed.sum(dim=1, keepdim=True)
        p_d = p_ed.sum(dim=0, keepdim=True)
        denom = p_e * p_d
        mask = (p_ed > 0) & (denom > 0)
        return float((p_ed[mask] * (p_ed[mask] / denom[mask]).log()).sum())

    def summary(self) -> dict:
        out = {}
        for layer in sorted(self.counts):
            p = self.frequencies(layer)
            out[layer] = {
                "utilization": p.tolist(),
                "dead_experts": [i for i, v in enumerate(p) if float(v) == 0.0],
                "min_freq": float(p.min()),
                "max_freq": float(p.max()),
                "routing_entropy": self.routing_entropy(layer),
                "specialization_mi": self.specialization_mi(layer),
                "total_selections": int(self.counts[layer].sum()),
            }
        return out

    def state_dict(self) -> dict:
        return {
            "counts": {k: v.clone() for k, v in self.counts.items()},
            "weight_sums": {k: v.clone() for k, v in self.weight_sums.items()},
            "domain_counts": {k: {d: t.clone() for d, t in v.items()}
                              for k, v in self.domain_counts.items()},
            "total_tokens": dict(self.total_tokens),
        }

    def load_state_dict(self, state: dict) -> None:
        self.counts = dict(state["counts"])
        self.weight_sums = dict(state["weight_sums"])
        self.domain_counts = {k: dict(v) for k, v in state.get("domain_counts", {}).items()}
        self.total_tokens = dict(state.get("total_tokens", {}))


def _find_routers(model: nn.Module, spec: MoEModelSpec) -> list[tuple[int, nn.Module]]:
    """Localiza módulos de gate/router correspondentes às camadas MoE."""
    layer_by_block = {l.block_name: l.layer for l in spec.layers}
    routers: list[tuple[int, nn.Module]] = []
    for name, module in model.named_modules():
        leaf = name.rsplit(".", 1)[-1].lower()
        if leaf not in ("gate", "router") and "router" not in leaf:
            continue
        # ignora sub-módulos internos de router (ex.: router.dense)
        if any(p in name for p in (".dense", ".linear")):
            continue
        parent = name.rsplit(".", 1)[0] if "." in name else ""
        if parent in layer_by_block:
            routers.append((layer_by_block[parent], module))
            continue
        # às vezes o router está em outro nome; tenta inferir pela camada
        li = _layer_index_from_name(parent)
        if li is not None and any(l.layer == li for l in spec.layers):
            routers.append((li, module))
    # deduplica
    seen = set()
    uniq = []
    for li, m in routers:
        if id(m) in seen:
            continue
        seen.add(id(m))
        uniq.append((li, m))
    return sorted(uniq, key=lambda x: x[0])


def router_indices_from_output(output, top_k: int) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Extrai (índices top-k, pesos top-k) de saídas heterogêneas de routers HF."""
    if isinstance(output, (tuple, list)):
        idx = None
        float_candidates: list[torch.Tensor] = []
        for item in output:
            if not torch.is_tensor(item) or item.dim() < 2:
                continue
            if item.dtype in (torch.long, torch.int, torch.int64, torch.int32):
                idx = item
            else:
                float_candidates.append(item)
        wts = next((t for t in float_candidates if t.shape[-1] == top_k), None)
        if wts is None and float_candidates:
            # prefere o tensor de menor última dimensão (probs do top-k)
            wts = min(float_candidates, key=lambda t: t.shape[-1])
        if idx is not None:
            return idx, wts
        # sem índices explícitos: usa logits/probs do primeiro tensor 2D+
        for item in output:
            if torch.is_tensor(item) and item.dim() >= 2 and item.shape[-1] > top_k:
                probs = torch.softmax(item.float(), dim=-1)
                vals, ind = torch.topk(probs, top_k, dim=-1)
                return ind, vals
        return None, None
    if torch.is_tensor(output) and output.dim() >= 2:
        probs = torch.softmax(output.float(), dim=-1)
        vals, ind = torch.topk(probs, top_k, dim=-1)
        return ind, vals
    return None, None


class RouterStatsCollector:
    """Coleciona estatísticas de roteamento via hooks."""

    def __init__(self, model: nn.Module, spec: MoEModelSpec):
        self.model = model
        self.spec = spec
        self.stats = RouterStats()
        self._handles = []

    def attach(self) -> None:
        layer_specs = {l.layer: l for l in self.spec.layers}
        for layer_idx, router in _find_routers(self.model, self.spec):
            ls = layer_specs[layer_idx]

            def hook(_mod, _inp, out, li=layer_idx, ls=ls):
                idx, wts = router_indices_from_output(out, ls.top_k or 1)
                if idx is None:
                    return
                # atribui rótulo de domínio corrente, se houver
                from src.calibration.activation_collector import CURRENT_DOMAIN
                domain = CURRENT_DOMAIN.get()
                self.stats.update(li, ls.num_experts, idx, wts, domain=domain)

            self._handles.append(router.register_forward_hook(hook))

    def detach(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
