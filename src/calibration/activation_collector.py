"""Coleta de estatísticas de ativação por expert/projeção.

Modos de ponderação:
  * ``full``: covariância C = X^T X / n + λI (exata; requer dim <= limite).
  * ``diag``: aproximação diagonal C ≈ diag(mean(x_j^2)) + λI (ASVD-like),
    memória O(dim) por matriz — usada quando a dimensão é grande.

O coletor acumula estatísticas incrementais (sem guardar ativações), o que
permite calibração com batch_size=1 em CPU.
"""
from __future__ import annotations

import contextvars
from dataclasses import dataclass, field

import torch
import torch.nn as nn

from src.discovery.model_inspector import MoEModelSpec, get_expert_weight, _layer_index_from_name

# Rótulo de domínio opcional para especialização por domínio (I(E;D)).
CURRENT_DOMAIN: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "amcl_domain", default=None
)


@dataclass
class RunningActivationStats:
    in_features: int
    full: bool
    outlier_sigma: float
    ridge_lambda: float
    count: int = 0
    sum_sq: torch.Tensor = None      # [in] float64
    gram: torch.Tensor | None = None  # [in, in] float64 se full
    sumsq_total: float = 0.0
    abs_sum: float = 0.0
    outliers: int = 0
    elements: int = 0

    def __post_init__(self):
        if self.sum_sq is None:
            self.sum_sq = torch.zeros(self.in_features, dtype=torch.float64)
        if self.full and self.gram is None:
            self.gram = torch.zeros(self.in_features, self.in_features, dtype=torch.float64)

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        x = x.detach().to(torch.float32).reshape(-1, self.in_features)
        n = x.shape[0]
        if n == 0:
            return
        xd = x.to(torch.float64)
        self.count += n
        self.sum_sq += (xd * xd).sum(dim=0)
        if self.full:
            self.gram += xd.T @ xd
        # outliers: |x| > sigma * rms(x) (rms global do batch)
        rms = float(x.square().mean().sqrt()) + 1e-8
        thr = self.outlier_sigma * rms
        self.outliers += int((x.abs() > thr).sum().item())
        self.elements += int(x.numel())

    @property
    def outlier_ratio(self) -> float:
        return self.outliers / max(self.elements, 1)

    def covariance(self) -> torch.Tensor:
        """C = X^T X / n + λI (ou versão diagonal)."""
        n = max(self.count, 1)
        lam = self.ridge_lambda
        if self.full:
            c = self.gram / n
            c.diagonal().add_(lam)
            return c.float()
        diag = self.sum_sq / n + lam
        return torch.diag(diag).float()

    def whitening_factor(self) -> torch.Tensor:
        """L tal que L L^T = C (Cholesky), em float32."""
        c = self.covariance()
        try:
            return torch.linalg.cholesky(c)
        except RuntimeError:
            # regularização adicional para matrizes mal condicionadas
            jitter = 1e-4 * float(c.diagonal().mean().abs()) + 1e-6
            c.diagonal().add_(jitter)
            return torch.linalg.cholesky(c)

    def state_dict(self) -> dict:
        return {
            "in_features": self.in_features, "full": self.full,
            "outlier_sigma": self.outlier_sigma, "ridge_lambda": self.ridge_lambda,
            "count": self.count, "sum_sq": self.sum_sq,
            "gram": self.gram, "sumsq_total": self.sumsq_total,
            "abs_sum": self.abs_sum, "outliers": self.outliers,
            "elements": self.elements,
        }

    @classmethod
    def from_state(cls, s: dict) -> "RunningActivationStats":
        obj = cls(in_features=s["in_features"], full=s["full"],
                  outlier_sigma=s["outlier_sigma"], ridge_lambda=s["ridge_lambda"])
        obj.count = s["count"]
        obj.sum_sq = s["sum_sq"]
        obj.gram = s.get("gram")
        obj.sumsq_total = s.get("sumsq_total", 0.0)
        obj.abs_sum = s.get("abs_sum", 0.0)
        obj.outliers = s["outliers"]
        obj.elements = s["elements"]
        return obj


@dataclass
class ActivationCollectorConfig:
    full_dim_limit: int = 1024
    outlier_sigma: float = 6.0
    ridge_lambda: float = 1e-3


class ActivationCollector:
    """Acumula estatísticas de ativações de entrada dos experts."""

    def __init__(self, model: nn.Module, spec: MoEModelSpec,
                 cfg: ActivationCollectorConfig | None = None):
        self.model = model
        self.spec = spec
        self.cfg = cfg or ActivationCollectorConfig()
        # (layer, proj, expert) -> RunningActivationStats
        self.stats: dict[tuple[int, str, int], RunningActivationStats] = {}
        self._handles = []
        self._pending_router: dict[int, torch.Tensor] = {}
        self._layer_by_block = {l.block_name: l.layer for l in spec.layers}

    def _get(self, key: tuple[int, str, int], in_features: int) -> RunningActivationStats:
        st = self.stats.get(key)
        if st is None:
            st = RunningActivationStats(
                in_features=in_features,
                full=in_features <= self.cfg.full_dim_limit,
                outlier_sigma=self.cfg.outlier_sigma,
                ridge_lambda=self.cfg.ridge_lambda,
            )
            self.stats[key] = st
        return st

    # ---------- hooks ----------
    def attach(self) -> None:
        self._handles = []
        for ls in self.spec.layers:
            block = self.model.get_submodule(ls.block_name) if ls.block_name else None
            if ls.fused:
                self._attach_fused(ls)
            else:
                self._attach_modulelist(ls)
        # router indices para o caminho fundido
        from src.calibration.expert_router_stats import _find_routers, router_indices_from_output
        layer_specs = {l.layer: l for l in self.spec.layers}
        for layer_idx, router in _find_routers(self.model, self.spec):
            ls = layer_specs[layer_idx]

            def rhook(_m, _inp, out, li=layer_idx, topk=ls.top_k or 1):
                idx, _ = router_indices_from_output(out, topk)
                if idx is not None:
                    self._pending_router[li] = idx.detach()

            self._handles.append(router.register_forward_hook(rhook))

    def _attach_modulelist(self, ls) -> None:
        experts = self.model.get_submodule(f"{ls.block_name}.experts") if ls.block_name else None
        if not isinstance(experts, nn.ModuleList):
            return
        # mapeia (expert, leaf) -> chave do spec
        key_map: dict[tuple[int, str], tuple[int, str, int, int]] = {}
        for m in ls.matrices:
            key_map[(m.expert, m.proj)] = (ls.layer, m.proj, m.expert, m.in_features)
        for e, expert in enumerate(experts):
            for pname, mod in expert.named_modules():
                if isinstance(mod, nn.Linear) and (e, pname) in key_map:
                    li, proj, ee, inf = key_map[(e, pname)]

                    def hook(_mod, inp, _out, key=(li, proj, ee), inf=inf):
                        if inp and torch.is_tensor(inp[0]):
                            self._get(key, inf).update(inp[0])

                    self._handles.append(mod.register_forward_hook(hook))

    def _attach_fused(self, ls) -> None:
        block = self.model.get_submodule(ls.block_name) if ls.block_name else None
        if block is None:
            return
        experts_mod = block.get_submodule("experts") if hasattr(block, "experts") else block
        # só suportamos o layout OLMoE gate_up_proj + down_proj por ora
        projs = {m.proj for m in ls.matrices}
        if not {"gate_up_proj", "down_proj"} <= projs:
            raise NotImplementedError(
                f"layout fundido não suportado na camada {ls.layer}: projeções {sorted(projs)}"
            )
        act_fn = getattr(experts_mod, "act_fn", None) or torch.nn.functional.silu

        def hook(_mod, inp, _out, ls=ls, act_fn=act_fn):
            if not inp or not torch.is_tensor(inp[0]):
                return
            # W_gu: [E, 2I, H] -> H é a dimensão de entrada do gate_up
            w_gu = self.model.get_parameter(f"{ls.block_name}.experts.gate_up_proj")
            w_down = self.model.get_parameter(f"{ls.block_name}.experts.down_proj")
            H = int(w_gu.shape[-1])
            hidden = inp[0].detach().reshape(-1, H)
            idx = self._pending_router.get(ls.layer)
            if idx is None:
                return
            idx2 = idx.reshape(-1, idx.shape[-1]) if idx.dim() > 1 else idx.reshape(-1, 1)
            tok = idx2.shape[0]
            if tok != hidden.shape[0]:
                # algumas arquiteturas passam hidden [B, T, H]; achata igual ao router
                hidden = hidden.reshape(-1, H)
            for e in range(ls.num_experts):
                mask = (idx2 == e)
                if not bool(mask.any()):
                    continue
                token_idx = mask.any(dim=1).nonzero(as_tuple=True)[0]
                xe = hidden[token_idx]
                self._get((ls.layer, "gate_up_proj", e), H).update(xe)
                # entrada do down_proj: act(gate)*up
                with torch.no_grad():
                    gu = xe.to(w_gu.dtype) @ w_gu[e].T
                    gate, up = gu.chunk(2, dim=-1)
                    inter = (act_fn(gate.float()) * up.float())
                self._get((ls.layer, "down_proj", e), inter.shape[1]).update(inter)

        self._handles.append(experts_mod.register_forward_hook(hook))

    def detach(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    # ---------- persistência ----------
    def state_dict(self) -> dict:
        return {f"{l}|{p}|{e}": st.state_dict() for (l, p, e), st in self.stats.items()}

    def load_state_dict(self, state: dict) -> None:
        self.stats = {}
        for k, v in state.items():
            l, p, e = k.split("|")
            self.stats[(int(l), p, int(e))] = RunningActivationStats.from_state(v)


def activation_summary(collector: ActivationCollector) -> dict:
    """Resumo serializável (sem matrizes) por matriz de expert."""
    out = {}
    for (l, p, e), st in collector.stats.items():
        out[f"{l}|{p}|{e}"] = {
            "count": st.count,
            "outlier_ratio": st.outlier_ratio,
            "full_covariance": st.full,
        }
    return out
