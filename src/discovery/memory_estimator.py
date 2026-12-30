"""Estimativas de memória para compressão CPU-first."""
from __future__ import annotations

from dataclasses import dataclass

from .model_inspector import MoEModelSpec


@dataclass
class MemoryEstimate:
    model_bytes: int
    expert_bytes: int
    single_expert_bytes: int
    largest_matrix_bytes: int
    recommended_peak_gb: float
    fits_budget: bool


def estimate_memory(spec: MoEModelSpec, dtype_bytes: int = 2,
                    max_ram_gb: float = 25.0) -> MemoryEstimate:
    """Estima pico de RAM para processar camada a camada.

    Assume: modelo em dtype_bytes + um expert por vez em float32 durante SVD
    + covariância sketch. O pico real é dominado pelo modelo carregado.
    """
    model_bytes = spec.total_params * dtype_bytes
    expert_bytes = spec.expert_params * dtype_bytes
    if spec.layers:
        first = spec.layers[0]
        single = sum(m.out_features * m.in_features for m in first.matrices) * 4
        largest = max(m.out_features * m.in_features for m in first.matrices) * 4
        num_experts = max(first.num_experts, 1)
    else:
        single, largest, num_experts = 0, 0, 1

    # pico: modelo fp16 + um expert fp32 + buffers SVD (W L, U, S, Vt) ~ 5x maior matriz
    peak = model_bytes + single + 6 * largest + 2 * 1024 ** 3
    # margem de segurança 15%
    peak *= 1.15
    return MemoryEstimate(
        model_bytes=model_bytes,
        expert_bytes=expert_bytes,
        single_expert_bytes=single,
        largest_matrix_bytes=largest,
        recommended_peak_gb=peak / 1024 ** 3,
        fits_budget=peak <= max_ram_gb * 1024 ** 3,
    )
