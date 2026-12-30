"""Fase 1 — Discovery: identifica arquitetura MoE, experts e dimensões.

Suporta dois layouts comuns em Hugging Face:
  * Experts fundidos (OLMoE): nn.Parameter [E, out, in] dentro de um módulo
    ``experts`` (ex.: ``OlmoeExperts.gate_up_proj``).
  * Experts como ModuleList (Mixtral/Qwen): ``experts[i].w1/w2/w3`` lineares.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Iterable

import torch
import torch.nn as nn

# Nomes de projeções por variante de arquitetura.
_MODULELIST_EXPERT_PROJS = ("w1", "w2", "w3", "gate_proj", "up_proj", "down_proj")
_FUSED_EXPERT_PROJS = ("gate_up_proj", "down_proj", "gate_proj", "up_proj")


@dataclass
class MatrixSpec:
    """Uma matriz de expert no formato linear y = x @ W.T (W: out x in)."""
    layer: int
    expert: int
    proj: str
    out_features: int
    in_features: int
    key: str                 # chave no state_dict original


@dataclass
class MoELayerSpec:
    layer: int
    block_name: str
    num_experts: int
    top_k: int
    matrices: list[MatrixSpec] = field(default_factory=list)
    fused: bool = False


@dataclass
class MoEModelSpec:
    model_id: str
    architecture: str
    dense: bool
    hidden_size: int
    intermediate_size: int
    num_layers: int
    layers: list[MoELayerSpec] = field(default_factory=list)
    total_params: int = 0
    expert_params: int = 0

    @property
    def num_experts(self) -> int:
        return self.layers[0].num_experts if self.layers else 0

    @property
    def top_k(self) -> int:
        return self.layers[0].top_k if self.layers else 0

    def expert_matrix_count(self) -> int:
        return sum(len(l.matrices) for l in self.layers)

    def to_dict(self) -> dict:
        return asdict(self)


def _find_moe_blocks(model: nn.Module) -> list[tuple[str, nn.Module]]:
    """Encontra blocos MoE pelo nome do atributo ``experts``.

    Retorna (prefixo_da_camada, bloco_experts) em ordem de camada.
    """
    found: list[tuple[int, str, nn.Module]] = []
    for name, module in model.named_modules():
        leaf = name.rsplit(".", 1)[-1]
        if leaf != "experts":
            continue
        # prefixo do bloco pai: ex "model.layers.3.mlp"
        parent = name.rsplit(".", 1)[0] if "." in name else ""
        layer_idx = _layer_index_from_name(parent)
        if layer_idx is None:
            layer_idx = len(found)
        found.append((layer_idx, origin_name(name), module))
    found.sort(key=lambda x: (x[0], x[1]))
    return found


def find_moe_blocks(model: nn.Module) -> list[tuple[int, str, nn.Module]]:
    """Público: lista de (layer_idx, block_name, experts_module)."""
    return _find_moe_blocks(model)


def origin_name(name: str) -> str:
    """Nome canônico do módulo experts (prefixo do bloco), ex 'model.layers.0.mlp'."""
    return name.rsplit(".", 1)[0] if "." in name else name


def _layer_index_from_name(name: str) -> int | None:
    parts = name.split(".")
    for i, p in enumerate(parts):
        if p == "layers" and i + 1 < len(parts) and parts[i + 1].isdigit():
            return int(parts[i + 1])
    return None


def _is_fused(experts: nn.Module) -> bool:
    if isinstance(experts, nn.ModuleList):
        return False
    for pname, param in experts.named_parameters(recurse=False):
        if pname in _FUSED_EXPERT_PROJS and param.dim() == 3:
            return True
    return False


def _inspect_fused(layer: int, block: str, experts: nn.Module) -> MoELayerSpec:
    mats: list[MatrixSpec] = []
    num_experts = 0
    for pname, param in experts.named_parameters(recurse=False):
        if pname not in _FUSED_EXPERT_PROJS or param.dim() != 3:
            continue
        E, out_f, in_f = param.shape
        num_experts = E
        for e in range(E):
            mats.append(MatrixSpec(
                layer=layer, expert=e, proj=pname,
                out_features=out_f, in_features=in_f,
                key=f"{block}.experts.{pname}#{e}",
            ))
    top_k = getattr(experts, "top_k", 0) or 0
    return MoELayerSpec(layer=layer, block_name=block, num_experts=num_experts,
                        top_k=top_k, matrices=mats, fused=True)


def _inspect_modulelist(layer: int, block: str, experts: nn.ModuleList) -> MoELayerSpec:
    mats: list[MatrixSpec] = []
    for e, expert in enumerate(experts):
        for pname, mod in expert.named_modules():
            if isinstance(mod, nn.Linear) and pname.split(".")[-1] in _MODULELIST_EXPERT_PROJS:
                mats.append(MatrixSpec(
                    layer=layer, expert=e, proj=pname,
                    out_features=mod.out_features, in_features=mod.in_features,
                    key=f"{block}.experts.{e}.{pname}.weight",
                ))
    # fallback: se nada casou, aceita qualquer Linear dentro do expert
    if not mats:
        for e, expert in enumerate(experts):
            for pname, mod in expert.named_modules():
                if isinstance(mod, nn.Linear):
                    mats.append(MatrixSpec(
                        layer=layer, expert=e, proj=pname,
                        out_features=mod.out_features, in_features=mod.in_features,
                        key=f"{block}.experts.{e}.{pname}.weight",
                    ))
    return MoELayerSpec(layer=layer, block_name=block, num_experts=len(experts),
                        top_k=0, matrices=mats, fused=False)


def inspect_model(model: nn.Module, model_id: str = "<in-memory>") -> MoEModelSpec:
    """Inspeciona um modelo já carregado e devolve o spec MoE."""
    cfg = getattr(model, "config", None)
    hidden = int(getattr(cfg, "hidden_size", 0) or 0)
    inter = int(getattr(cfg, "intermediate_size", 0) or 0)
    n_layers = int(getattr(cfg, "num_hidden_layers", 0) or 0)
    arch = getattr(cfg, "architectures", None) or [type(model).__name__]
    arch_name = arch[0] if isinstance(arch, list) and arch else str(arch)
    top_k_cfg = int(getattr(cfg, "num_experts_per_tok", 0) or getattr(cfg, "top_k", 0) or 0)
    num_experts_cfg = int(getattr(cfg, "num_local_experts", 0) or getattr(cfg, "num_experts", 0) or 0)

    blocks = _find_moe_blocks(model)
    layers: list[MoELayerSpec] = []
    for layer_idx, block_name, experts in blocks:
        if _is_fused(experts):
            spec = _inspect_fused(layer_idx, block_name, experts)
        elif isinstance(experts, nn.ModuleList):
            spec = _inspect_modulelist(layer_idx, block_name, experts)
        else:
            continue
        if not spec.matrices:
            continue
        spec.top_k = spec.top_k or top_k_cfg
        if not spec.num_experts:
            spec.num_experts = num_experts_cfg
        layers.append(spec)

    total_params = sum(p.numel() for p in model.parameters())
    expert_params = 0
    for l in layers:
        expert_params += sum(m.out_features * m.in_features for m in l.matrices)

    if not layers:
        return MoEModelSpec(model_id=model_id, architecture=arch_name, dense=True,
                            hidden_size=hidden, intermediate_size=inter,
                            num_layers=n_layers, layers=[], total_params=total_params,
                            expert_params=0)

    # completa dimensões faltantes a partir das matrizes
    if not hidden and layers[0].matrices:
        # assume projeção cuja entrada é o hidden
        hidden = max(m.in_features for m in layers[0].matrices)
    if not inter:
        inter = max(m.out_features for m in layers[0].matrices)

    return MoEModelSpec(
        model_id=model_id, architecture=arch_name, dense=False,
        hidden_size=hidden, intermediate_size=inter,
        num_layers=len(layers), layers=layers,
        total_params=total_params, expert_params=expert_params,
    )


def get_expert_weight(model: nn.Module, spec: MatrixSpec) -> torch.Tensor:
    """Obtém a matriz W (out x in) de um expert, sem copiá-la."""
    if "#" in spec.key:
        name, e = spec.key.split("#")
        param = model.get_parameter(name)
        return param[int(e)]
    name = spec.key[: -len(".weight")] if spec.key.endswith(".weight") else spec.key
    return model.get_parameter(name)


def set_expert_weight(model: nn.Module, spec: MatrixSpec, value: torch.Tensor) -> None:
    """Escreve a matriz W (out x in) de volta no modelo."""
    if "#" in spec.key:
        name, e = spec.key.split("#")
        with torch.no_grad():
            model.get_parameter(name)[int(e)].copy_(value)
        return
    name = spec.key[: -len(".weight")] if spec.key.endswith(".weight") else spec.key
    with torch.no_grad():
        model.get_parameter(name).copy_(value)


def iter_matrices(spec: MoEModelSpec, layers: Iterable[int] | None = None):
    allowed = set(layers) if layers is not None else None
    for layer in spec.layers:
        if allowed is not None and layer.layer not in allowed:
            continue
        yield from layer.matrices
