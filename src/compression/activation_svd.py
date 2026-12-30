"""MoE-SVD ponderada por ativações.

Dado W (out x in) e a covariância das ativações de entrada C = X^T X / n + λI
com fator de Cholesky L (C = L L^T):

    W_aw = W L
    W_aw = U Σ V^T                         (SVD)
    W'   = U_r Σ_r V_r^T L^{-1} = A_r B_r

Fatores para armazenamento/inferência:
    A_r = U_r Σ_r            (out x r)
    B_r = V_r^T L^{-1}       (r x in)

Assim W' = A_r @ B_r e a inferência calcula y = x @ B_r^T @ A_r^T.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class SVDResult:
    A: torch.Tensor        # [out, r]  (U_r Σ_r)
    B: torch.Tensor        # [r, in]   (V_r^T L^{-1})
    singular_values: torch.Tensor  # [k] spectrum completo (k = min(out, in))
    full_rank: int
    in_features: int
    out_features: int

    @property
    def rank(self) -> int:
        return int(self.A.shape[1])

    def reconstruct(self) -> torch.Tensor:
        return self.A @ self.B

    def truncated(self, rank: int) -> "SVDResult":
        r = max(1, min(int(rank), self.full_rank))
        return SVDResult(
            A=self.A[:, :r].contiguous(),
            B=self.B[:r, :].contiguous(),
            singular_values=self.singular_values,
            full_rank=self.full_rank,
            in_features=self.in_features,
            out_features=self.out_features,
        )


class ActivationSVD:
    """Computa a SVD ponderada para uma matriz de expert."""

    def __init__(self, use_activation_weighting: bool = True, ridge: float = 0.0):
        self.use_activation_weighting = use_activation_weighting
        self.ridge = ridge

    def fit(self, W: torch.Tensor, covariance: torch.Tensor | None = None,
            rank: int | None = None, oversample: int = 10,
            randomized_min_dim: int = 256) -> SVDResult:
        """W: [out, in]; covariance: C [in, in] (opcional).

        Se ``rank`` for informado e muito menor que min(out, in), usa SVD
        aleatorizada (``torch.svd_lowrank``) para acelerar em CPU. Caso
        contrário, usa SVD completa (LAPACK).
        """
        W32 = W.detach().to(torch.float32)
        out_f, in_f = W32.shape
        if covariance is not None and self.use_activation_weighting:
            C = covariance.detach().to(torch.float32)
            if C.shape != (in_f, in_f):
                raise ValueError(f"covariância {tuple(C.shape)} incompatível com W {tuple(W32.shape)}")
            L = self._cholesky(C)
            W_aw = W32 @ L
        else:
            L = None
            W_aw = W32

        min_dim = min(out_f, in_f)
        use_randomized = (
            rank is not None and min_dim >= randomized_min_dim
            and int(rank) + oversample < 0.5 * min_dim
        )
        if use_randomized:
            q = min(int(rank) + oversample, min_dim)
            U, S, V = torch.svd_lowrank(W_aw, q=q, niter=2)
            # torch.svd_lowrank: W_aw ≈ U diag(S) V^T (V: [in, q])
            A = U * S.unsqueeze(0)
            Vh = V.T
        else:
            U, S, Vh = torch.linalg.svd(W_aw, full_matrices=False)
            A = U * S.unsqueeze(0)
        # B = V^T L^{-1}
        if L is not None:
            Linv = torch.linalg.inv(L)
            B = Vh @ Linv
        else:
            B = Vh
        k = S.numel()
        return SVDResult(A=A.contiguous(), B=B.contiguous(), singular_values=S,
                         full_rank=min_dim, in_features=in_f, out_features=out_f)

    @staticmethod
    def _cholesky(C: torch.Tensor) -> torch.Tensor:
        try:
            return torch.linalg.cholesky(C)
        except RuntimeError:
            diag = C.diagonal()
            scale = float(diag.mean().abs()) if diag.numel() else 1.0
            jitter = max(1e-4 * scale, 1e-6)
            for mult in (1.0, 10.0, 100.0, 1000.0):
                C2 = C.clone()
                C2.diagonal().add_(jitter * mult)
                try:
                    return torch.linalg.cholesky(C2)
                except RuntimeError:
                    continue
            # último recurso: autodecomposição com piso
            evals, evecs = torch.linalg.eigh(C)
            floor = max(1e-6, 1e-6 * float(evals.abs().max()))
            evals = evals.clamp_min(floor)
            return (evecs * evals.sqrt()) .contiguous()


def reconstruction_error(W: torch.Tensor, W_hat: torch.Tensor) -> dict:
    diff = W.detach().float() - W_hat.detach().float()
    rel = float(diff.norm() / (W.detach().float().norm() + 1e-12))
    return {"relative_frobenius_error": rel}


def weighted_reconstruction_error(W: torch.Tensor, A: torch.Tensor, B: torch.Tensor,
                                  covariance: torch.Tensor | None) -> float:
    """||(W - A B) C^{1/2}||_F / ||W C^{1/2}||_F (ou Frobenius simples)."""
    W32 = W.detach().float()
    Wh = (A.float() @ B.float())
    D = W32 - Wh
    if covariance is None:
        return float(D.norm() / (W32.norm() + 1e-12))
    try:
        L = torch.linalg.cholesky(covariance.float())
    except RuntimeError:
        evals, evecs = torch.linalg.eigh(covariance.float())
        L = evecs * evals.clamp_min(0).sqrt()
    num = (D @ L).norm()
    den = (W32 @ L).norm()
    return float(num / (den + 1e-12))
