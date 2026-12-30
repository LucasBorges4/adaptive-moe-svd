"""Compartilhamento de matrizes V (fator direito B) entre experts.

Para cada grupo (camada, projeção), escolhe até ``top_k_u`` experts âncora
(maior importância). Cada outro expert é atribuído ao âncora cujo subespaço
de linhas de B é mais parecido (similaridade por ângulos principais). Depois
o fator A do expert é re-ajustado por mínimos quadrados para o B
compartilhado:

    A_i = W_i B^T (B B^T + εI)^{-1}

Isso preserva a aproximação de W_i dado o B fixo (não é apenas copiar B).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch


@dataclass
class FactorEntry:
    key: str
    layer: int
    proj: str
    expert: int
    W: torch.Tensor            # [out, in]
    A: torch.Tensor            # [out, r]
    B: torch.Tensor            # [r, in]
    importance: float = 1.0

    @property
    def rank(self) -> int:
        return int(self.B.shape[0])


@dataclass
class SharingReport:
    shared_B: dict[str, torch.Tensor] = field(default_factory=dict)       # cluster id -> B
    assignments: dict[str, str] = field(default_factory=dict)             # key -> cluster id
    new_A: dict[str, torch.Tensor] = field(default_factory=dict)          # key -> A refit
    n_clusters: dict[str, int] = field(default_factory=dict)              # (layer,proj) -> c
    refit_errors: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "n_clusters": {f"{l}|{p}": c for (l, p), c in self.n_clusters.items()},
            "assignments": self.assignments,
            "refit_errors": self.refit_errors,
        }


def _orthonormal_rows(B: torch.Tensor) -> torch.Tensor:
    """Base ortonormal do espaço de linhas de B (r x in) -> Q (r x in)."""
    Bf = B.float()
    # QR de B^T: Q (in x r)
    Q, _ = torch.linalg.qr(Bf.T, mode="reduced")
    return Q.T  # r x in


def _subspace_similarity(Qi: torch.Tensor, Qa: torch.Tensor) -> float:
    r = min(Qi.shape[0], Qa.shape[0])
    if r == 0:
        return 0.0
    M = Qi[:r] @ Qa[:r].T
    return float((M * M).sum() / r)


def _refit_A(W: torch.Tensor, B: torch.Tensor) -> tuple[torch.Tensor, float]:
    """A ótimo para W ≈ A B: A = W B^T (B B^T)^-1."""
    W32, B32 = W.float(), B.float()
    BBt = B32 @ B32.T
    scale = float(BBt.diagonal().mean().abs()) if BBt.numel() else 1.0
    BBt = BBt + torch.eye(BBt.shape[0]) * (1e-5 * max(scale, 1e-6))
    A = torch.linalg.solve(BBt, (W32 @ B32.T).T).T
    err = float((W32 - A @ B32).norm() / (W32.norm() + 1e-12))
    return A, err


def share_right_factors(entries: list[FactorEntry], top_k_u: int = 2,
                        share_v: bool = True, importance_key: str = "importance") -> SharingReport:
    """Agrupa entradas de uma mesma projeção/camada e compartilha B."""
    report = SharingReport()
    if not entries:
        return report
    layer, proj = entries[0].layer, entries[0].proj

    if not share_v or len(entries) <= 1:
        for e in entries:
            cid = f"{layer}|{proj}|e{e.expert}"
            report.shared_B[cid] = e.B
            report.assignments[e.key] = cid
            report.new_A[e.key] = e.A
        report.n_clusters[(layer, proj)] = len(entries)
        return report

    c = max(1, min(int(top_k_u), len(entries)))
    ordered = sorted(entries, key=lambda e: getattr(e, importance_key), reverse=True)
    anchors = ordered[:c]
    anchor_q = {a.key: _orthonormal_rows(a.B) for a in anchors}
    cluster_entries: dict[str, list[FactorEntry]] = {a.key: [a] for a in anchors}
    cluster_B: dict[str, torch.Tensor] = {a.key: a.B for a in anchors}

    for e in entries:
        if e.key in cluster_B:
            continue
        Qi = _orthonormal_rows(e.B)
        best = max(anchors, key=lambda a: _subspace_similarity(Qi, anchor_q[a.key]))
        cluster_entries[best.key].append(e)

    for anchor in anchors:
        B_anchor = cluster_B[anchor.key]
        cid = f"{layer}|{proj}|c{anchor.expert}"
        report.shared_B[cid] = B_anchor
        for e in cluster_entries[anchor.key]:
            # usa no máximo min(rank_e, rank_anchor) linhas de B_anchor
            r_use = min(e.rank, anchor.rank)
            B_use = B_anchor[:r_use]
            A_new, err = _refit_A(e.W, B_use)
            report.new_A[e.key] = A_new
            report.assignments[e.key] = cid
            report.refit_errors[e.key] = err
    report.n_clusters[(layer, proj)] = len(anchors)
    return report
