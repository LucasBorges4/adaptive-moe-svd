"""Redundancy Detector: similaridade entre experts e entre neurônios.

Métricas:
  * cosine de pesos achatados entre experts (por camada/projeção);
  * redundância de linhas (neurônios) dentro de cada matriz: fração de pares
    de linhas com |cos| acima do limiar;
  * clusters de experts redundantes (union-find por limiar de similaridade).
"""
from __future__ import annotations

import torch

from src.discovery.model_inspector import MoEModelSpec, get_expert_weight


@torch.no_grad()
def expert_weight_similarity(model, spec: MoEModelSpec, layer: int,
                             proj: str) -> dict:
    ls = next(l for l in spec.layers if l.layer == layer)
    mats = {m.expert: m for m in ls.matrices if m.proj == proj}
    exps = sorted(mats)
    vecs = []
    for e in exps:
        W = get_expert_weight(model, mats[e]).detach().float().reshape(-1)
        vecs.append(W / (W.norm() + 1e-12))
    V = torch.stack(vecs)  # [E, numel]
    sim = V @ V.T  # [E, E]
    return {"experts": exps, "cosine": sim.tolist()}


def cluster_by_similarity(experts: list[int], sim: torch.Tensor,
                          threshold: float = 0.95) -> dict:
    parent = {e: e for e in experts}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    pairs = []
    n = len(experts)
    for i in range(n):
        for j in range(i + 1, n):
            if float(sim[i, j]) >= threshold:
                pairs.append({"expert_a": experts[i], "expert_b": experts[j],
                              "cosine": float(sim[i, j])})
                union(experts[i], experts[j])
    groups: dict[int, list[int]] = {}
    for e in experts:
        groups.setdefault(find(e), []).append(e)
    clusters = [sorted(v) for v in groups.values() if len(v) > 1]
    return {"pairs": pairs, "clusters": clusters,
            "redundant_experts": sorted({e for c in clusters for e in c})}


@torch.no_grad()
def row_redundancy(W: torch.Tensor, threshold: float = 0.95,
                   max_rows: int = 1024) -> dict:
    """Fração de pares de linhas (neurônios de saída) com |cos| >= threshold."""
    X = W.detach().float()
    if X.shape[0] > max_rows:
        # amostra determinística de linhas
        idx = torch.linspace(0, X.shape[0] - 1, max_rows).long()
        X = X[idx]
    X = X - X.mean(dim=1, keepdim=True)
    X = X / (X.norm(dim=1, keepdim=True) + 1e-12)
    sim = X @ X.T
    n = X.shape[0]
    if n < 2:
        return {"row_redundancy": 0.0, "n_rows_sampled": n}
    off = sim.abs()
    mask = torch.triu(torch.ones_like(off, dtype=torch.bool), diagonal=1)
    vals = off[mask]
    return {
        "row_redundancy": float((vals >= threshold).float().mean()),
        "mean_abs_row_cosine": float(vals.mean()),
        "n_rows_sampled": n,
    }


@torch.no_grad()
def detect_redundancy(model, spec: MoEModelSpec, threshold: float = 0.95,
                      layers: list[int] | None = None,
                      row_check_proj: str | None = None) -> dict:
    """Mapa de redundância por camada/projeção."""
    allowed = set(layers) if layers is not None else None
    out: dict[str, dict] = {}
    for ls in spec.layers:
        if allowed is not None and ls.layer not in allowed:
            continue
        projs = sorted({m.proj for m in ls.matrices})
        for proj in projs:
            sim_info = expert_weight_similarity(model, spec, ls.layer, proj)
            sim = torch.tensor(sim_info["cosine"])
            clus = cluster_by_similarity(sim_info["experts"], sim, threshold)
            E = len(sim_info["experts"])
            off = sim[~torch.eye(E, dtype=torch.bool)] if E > 1 else sim.reshape(-1)
            key = f"{ls.layer}|{proj}"
            out[key] = {
                "cosine": sim_info["cosine"],
                "mean_offdiag_cosine": float(off.mean()) if off.numel() else 0.0,
                **clus,
            }
            if row_check_proj is None or row_check_proj == proj:
                # checa redundância de linhas no primeiro expert como amostra
                first = next(m for m in ls.matrices if m.proj == proj)
                W = get_expert_weight(model, first)
                out[key]["row_redundancy_expert0"] = row_redundancy(W, threshold)
    return out
