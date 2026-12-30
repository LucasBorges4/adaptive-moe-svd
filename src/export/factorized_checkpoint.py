"""Checkpoint Hugging Face fatorizado (formato amcl-factorized-v1).

Layout do diretório:

    checkpoint/
      config.json            configuração HF do modelo (para from_config)
      base.safetensors       todos os parâmetros exceto matrizes dos experts
      factors.safetensors    fatores A/B (e matrizes densas mantidas intactas)
      manifest.json          mapeamento expert -> fatores / denso
      tokenizer files        (opcional)

O loader ``load_factorized_checkpoint`` instancia o modelo a partir de
config.json, carrega base + fatores e substitui os experts por módulos de
baixo rank que executam y = x @ B^T @ A^T, compartilhando o tensor B entre
experts do mesmo cluster (sem reconstruir as matrizes densas).

Registro por (layer, proj, expert):
  * lowrank: {"kind": "lowrank", "A": key, "B": key, "rank": int}
  * dense:   {"kind": "dense", "T": key, "shape": [out, in]}

Um mesmo tensor B é armazenado uma única vez e referenciado por vários
experts (deduplicação por identidade do objeto torch.Tensor).
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file, load_file

from src.discovery.model_inspector import (
    MoEModelSpec, get_expert_weight, iter_matrices,
)

FORMAT_VERSION = "amcl-factorized-v1"
_EMPTY_KEY = "__amcl_empty__"


# --------------------------------------------------------------------------
# Módulos de inferência fatorizados
# --------------------------------------------------------------------------
class LowRankLinear(nn.Module):
    """Linear fatorizado: y = x @ B^T @ A^T, W' = A @ B (out x in)."""

    def __init__(self, A: torch.Tensor, B: torch.Tensor):
        super().__init__()
        self.in_features = int(B.shape[1])
        self.out_features = int(A.shape[0])
        self.rank = int(B.shape[0])
        self.A = nn.Parameter(A.detach().clone().contiguous(), requires_grad=False)
        self.B = nn.Parameter(B.detach().clone().contiguous(), requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.nn.functional.linear(x.to(self.B.dtype), self.B)
        return torch.nn.functional.linear(h, self.A)


class _FactorizedExpert(nn.Module):
    """Expert de um layout fundido (ex.: OLMoE gate_up_proj + down_proj)."""

    def __init__(self, projections: dict[str, tuple[str, Any]], act_fn):
        super().__init__()
        self.projections = projections  # proj -> ("lowrank", A, B) | ("dense", W)
        self.act_fn = act_fn
        for i, (proj, val) in enumerate(projections.items()):
            kind = val[0]
            if kind == "lowrank":
                self.register_buffer(f"p{i}_A", val[1].contiguous(), persistent=False)
                self.register_buffer(f"p{i}_B", val[2].contiguous(), persistent=False)
            else:
                self.register_buffer(f"p{i}_W", val[1].contiguous(), persistent=False)
        self._idx = {proj: i for i, proj in enumerate(projections.keys())}

    def linear(self, proj: str, x: torch.Tensor) -> torch.Tensor:
        i = self._idx[proj]
        kind = self.projections[proj][0]
        if kind == "dense":
            W = getattr(self, f"p{i}_W")
            return F.linear(x, W)
        A = getattr(self, f"p{i}_A")
        B = getattr(self, f"p{i}_B")
        h = F.linear(x.to(B.dtype), B)
        return F.linear(h, A)


class FactorizedOlmoeExperts(nn.Module):
    """Substitui OlmoeExperts executando fatores sem reconstruir W."""

    def __init__(self, experts: list[_FactorizedExpert], num_experts: int, act_fn):
        super().__init__()
        self.experts = nn.ModuleList(experts)
        self.num_experts = num_experts
        self.act_fn = act_fn

    def forward(self, hidden_states, top_k_index, top_k_weights):
        final_hidden_states = torch.zeros_like(hidden_states)
        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1)
            expert_mask = expert_mask.permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
        for expert_idx in expert_hit:
            e = int(expert_idx[0])
            if e == self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[e])
            current_state = hidden_states[token_idx]
            exp = self.experts[e]
            gu = exp.linear("gate_up_proj", current_state)
            gate, up = gu.chunk(2, dim=-1)
            cur = exp.act_fn(gate) * up
            cur = exp.linear("down_proj", cur)
            cur = cur * top_k_weights[token_idx, top_k_pos, None]
            final_hidden_states.index_add_(0, token_idx, cur.to(final_hidden_states.dtype))
        return final_hidden_states


# --------------------------------------------------------------------------
# Save
# --------------------------------------------------------------------------
def save_factorized_checkpoint(
    model: nn.Module,
    spec: MoEModelSpec,
    records: dict[tuple[int, str], dict[int, dict]],
    out_dir: str | Path,
    tokenizer=None,
    metadata: dict | None = None,
    base_state: dict[str, torch.Tensor] | None = None,
) -> dict:
    """Salva checkpoint fatorizado.

    ``records[(layer, proj)][expert]`` =
        {"kind": "lowrank", "A": Tensor, "B": Tensor}
        ou {"kind": "dense", "W": Tensor}
    Tensores B com o mesmo objeto/armazenamento são gravados uma única vez.
    """
    out = Path(out_dir)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)

    # config do modelo
    model.config.save_pretrained(str(out))

    # identifica chaves de experts excluídas do base state
    excluded: set[str] = set()
    for ls in spec.layers:
        projs = {p for (l, p) in records.keys() if l == ls.layer}
        for m in ls.matrices:
            if m.proj not in projs:
                continue
            if "#" in m.key:
                name = m.key.split("#")[0]
                excluded.add(name)
            else:
                excluded.add(m.key)

    if base_state is None:
        base_state = model.state_dict()
    base_tensors = {}
    for k, v in base_state.items():
        if k in excluded:
            continue
        if not torch.is_tensor(v):
            continue
        base_tensors[k] = v.detach().cpu().contiguous().clone()

    # fatores
    factor_tensors: dict[str, torch.Tensor] = {}
    manifest_layers: list[dict] = []
    b_key_by_id: dict[tuple[int, int, str], str] = {}
    b_counter: dict[tuple[int, str], int] = {}
    param_counts = {"original": 0, "compressed": 0, "dense_kept": 0}

    for ls in spec.layers:
        # agrupa por projeção para gerar chaves estáveis
        projs = sorted({p for (l, p) in records.keys() if l == ls.layer})
        for proj in projs:
            exp_records = records[(ls.layer, proj)]
            manifest_experts: dict[str, dict] = {}
            n_experts = ls.num_experts
            for e in range(n_experts):
                rec = exp_records.get(e)
                if rec is None:
                    # fallback: mantém a matriz original densa
                    spec_m = [m for m in ls.matrices if m.expert == e and m.proj == proj]
                    if not spec_m:
                        continue
                    W = get_expert_weight(model, spec_m[0]).detach().cpu()
                    rec = {"kind": "dense", "W": W}
                base_key = f"L{ls.layer}.{proj}.e{e}"
                if rec["kind"] == "dense":
                    W = rec["W"].detach().cpu().contiguous().clone()
                    tkey = f"{base_key}.T"
                    factor_tensors[tkey] = W
                    manifest_experts[str(e)] = {
                        "kind": "dense", "T": tkey, "shape": list(W.shape),
                    }
                    param_counts["dense_kept"] += int(W.numel())
                elif rec["kind"] == "lowrank":
                    A = rec["A"].detach().cpu().contiguous().clone()
                    B = rec["B"].detach().cpu().contiguous()
                    akey = f"{base_key}.A"
                    factor_tensors[akey] = A
                    # deduplica B: por cluster (cid) quando disponível,
                    # senão por identidade/armazenamento do tensor
                    if rec.get("cid") is not None:
                        sid = ("cid", ls.layer, proj, str(rec["cid"]))
                    else:
                        sid = ("obj", id(rec["B"]), int(B.data_ptr()))
                    bid_key = b_key_by_id.get(sid)
                    if bid_key is None:
                        cnt = b_counter.get((ls.layer, proj), 0)
                        b_counter[(ls.layer, proj)] = cnt + 1
                        bid_key = f"L{ls.layer}.{proj}.b{cnt}.B"
                        b_key_by_id[sid] = bid_key
                        factor_tensors[bid_key] = B
                    rank = int(A.shape[1])
                    manifest_experts[str(e)] = {
                        "kind": "lowrank", "A": akey, "B": bid_key,
                        "rank": rank, "shape": [int(A.shape[0]), int(B.shape[1])],
                    }
                    param_counts["compressed"] += int(A.numel() + B.numel())
                else:
                    raise ValueError(f"tipo de registro desconhecido: {rec['kind']}")

            manifest_layers.append({
                "layer": ls.layer, "block": ls.block_name,
                "fused": ls.fused, "proj": proj,
                "num_experts": n_experts, "top_k": ls.top_k,
                "experts": manifest_experts,
            })

    if not base_tensors:
        base_tensors[_EMPTY_KEY] = torch.zeros(1, dtype=torch.float32)
    if not factor_tensors:
        factor_tensors[_EMPTY_KEY] = torch.zeros(1, dtype=torch.float32)

    save_file(base_tensors, str(out / "base.safetensors"))
    save_file(factor_tensors, str(out / "factors.safetensors"))

    manifest = {
        "format": FORMAT_VERSION,
        "model_id": spec.model_id,
        "architecture": spec.architecture,
        "dense": spec.dense,
        "hidden_size": spec.hidden_size,
        "intermediate_size": spec.intermediate_size,
        "tokenizer_saved": tokenizer is not None,
        "layers": manifest_layers,
        "param_counts": param_counts,
        "metadata": metadata or {},
    }
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    if tokenizer is not None:
        tokenizer.save_pretrained(str(out))

    total_bytes = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    manifest["total_bytes"] = total_bytes
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return manifest


# --------------------------------------------------------------------------
# Load
# --------------------------------------------------------------------------
def _instantiate_model(out: Path, dtype: torch.dtype | None, trust_remote_code: bool):
    from transformers import AutoConfig, AutoModelForCausalLM
    config = AutoConfig.from_pretrained(str(out), trust_remote_code=trust_remote_code)
    kwargs = {"trust_remote_code": trust_remote_code}
    if dtype is not None:
        try:
            model = AutoModelForCausalLM.from_config(config, dtype=dtype, **kwargs)
        except TypeError:
            try:
                model = AutoModelForCausalLM.from_config(config, torch_dtype=dtype, **kwargs)
            except TypeError:
                model = AutoModelForCausalLM.from_config(config, **kwargs)
                model.to(dtype)
    else:
        model = AutoModelForCausalLM.from_config(config, **kwargs)
    return model


def _replace_module(parent: nn.Module, path: str, new_module: nn.Module) -> None:
    parts = path.split(".")
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], new_module)


def _get_module(root: nn.Module, path: str) -> nn.Module:
    cur = root
    for p in path.split("."):
        cur = getattr(cur, p)
    return cur


def load_factorized_checkpoint(path: str | Path, device: str = "cpu",
                               dtype: torch.dtype | None = None,
                               trust_remote_code: bool = False) -> nn.Module:
    """Carrega checkpoint fatorizado e devolve modelo pronto para forward."""
    from safetensors.torch import load_file as _load
    from transformers.activations import ACT2FN

    out = Path(path)
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("format") != FORMAT_VERSION:
        raise ValueError(f"formato desconhecido: {manifest.get('format')}")

    model = _instantiate_model(out, dtype, trust_remote_code)

    base = _load(str(out / "base.safetensors"))
    base.pop(_EMPTY_KEY, None)
    missing, unexpected = model.load_state_dict(base, strict=False)
    if unexpected:
        raise RuntimeError(f"chaves inesperadas na base: {unexpected[:5]}")
    # chaves faltantes devem ser apenas matrizes de experts
    allowed_missing_prefixes = tuple(
        sorted({
            (f"{e['block']}.experts.{e['proj']}" if e["fused"]
             else f"{e['block']}.experts.")
            for e in manifest["layers"]
        })
    )
    bad_missing = [k for k in missing if not k.startswith(allowed_missing_prefixes)]
    if bad_missing:
        raise RuntimeError(f"chaves ausentes na base: {bad_missing[:5]}")

    factors = _load(str(out / "factors.safetensors"))
    factors.pop(_EMPTY_KEY, None)

    # agrupa manifest por (layer, block)
    by_layer: dict[int, list[dict]] = {}
    for entry in manifest["layers"]:
        by_layer.setdefault(int(entry["layer"]), []).append(entry)

    for layer, entries in by_layer.items():
        block_name = entries[0]["block"]
        block = model.get_submodule(block_name)
        fused = bool(entries[0]["fused"])

        if fused:
            num_experts = int(entries[0]["num_experts"])
            projs = {e["proj"] for e in entries}
            if projs != {"gate_up_proj", "down_proj"}:
                raise NotImplementedError(
                    f"layout fundido fatorizado suportado apenas para experts "
                    f"gate_up_proj+down_proj (OLMoE/Mixtral 5.x); encontrado {sorted(projs)}"
                )
            old_experts = block.experts
            act_fn = getattr(old_experts, "act_fn", None)
            if act_fn is None:
                cfg = getattr(model, "config", None)
                act_fn = ACT2FN[getattr(cfg, "hidden_act", "silu")]
            factorized_experts = []
            for e in range(num_experts):
                projections: dict[str, tuple] = {}
                for entry in entries:
                    proj = entry["proj"]
                    er = entry["experts"][str(e)]
                    if er["kind"] == "lowrank":
                        projections[proj] = ("lowrank", factors[er["A"]], factors[er["B"]])
                    else:
                        projections[proj] = ("dense", factors[er["T"]])
                factorized_experts.append(_FactorizedExpert(projections, act_fn))
            block.experts = FactorizedOlmoeExperts(
                factorized_experts, num_experts, act_fn
            )
        else:
            experts_mod = block.experts
            for entry in entries:
                proj_path = entry["proj"]
                for e_str, er in entry["experts"].items():
                    e = int(e_str)
                    expert = experts_mod[e]
                    if er["kind"] == "lowrank":
                        new_mod = LowRankLinear(factors[er["A"]], factors[er["B"]])
                        _replace_module(expert, proj_path, new_mod)
                    else:
                        mod = _get_module(expert, proj_path)
                        if not isinstance(mod, nn.Linear):
                            raise RuntimeError(
                                f"registro denso para módulo não-linear: {block_name}.experts.{e}.{proj_path}"
                            )
                        with torch.no_grad():
                            mod.weight.copy_(factors[er["T"]].to(mod.weight.dtype))

    model.eval()
    model.to(device)
    if dtype is not None:
        model.to(dtype)
    return model
