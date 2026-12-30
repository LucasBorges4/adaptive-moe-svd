"""Export de checkpoints Hugging Face densos (compatibilidade llama.cpp)."""
from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn as nn

from src.discovery.model_inspector import MoEModelSpec
from src.export.factorized_checkpoint import FORMAT_VERSION, _EMPTY_KEY


def export_dense_checkpoint(model: torch.nn.Module, out_dir: str | Path,
                            tokenizer=None, spec: MoEModelSpec | None = None) -> Path:
    """Salva um modelo HF denso (pesos completos) — uso com llama.cpp."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out), safe_serialization=True)
    if tokenizer is not None:
        tokenizer.save_pretrained(str(out))
    if spec is not None:
        (out / "amcl_original_spec.json").write_text(
            json.dumps(spec.to_dict(), indent=2), encoding="utf-8"
        )
    return out


def _set_submodule_weight(parent: nn.Module, path: str, weight: torch.Tensor) -> None:
    """Escreve weight em um módulo Linear identificado por caminho relativo."""
    parts = path.split(".")
    cur = parent
    for p in parts[:-1]:
        cur = getattr(cur, p)
    leaf = parts[-1]
    if leaf == "weight":
        # path já aponta para o parâmetro
        mod = cur
        mod.weight = nn.Parameter(weight.to(mod.weight.dtype))
        return
    mod = getattr(cur, leaf)
    if not isinstance(mod, nn.Linear):
        raise RuntimeError(f"módulo não-linear em {path}: {type(mod).__name__}")
    mod.weight = nn.Parameter(weight.to(mod.weight.dtype))


def materialize_factorized_model(ckpt_dir: str | Path, device: str = "cpu",
                                 trust_remote_code: bool = False) -> nn.Module:
    """Reconstrói as matrizes W' = A @ B e devolve o modelo denso compatível.

    Atenção: perde a economia de armazenamento/RAM (matrizes voltam ao shape
    original), mas recupera compatibilidade com runtimes que só leem
    checkpoints HF densos (ex.: conversão para GGUF/llama.cpp).
    """
    from safetensors.torch import load_file
    from transformers import AutoConfig, AutoModelForCausalLM

    out = Path(ckpt_dir)
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("format") != FORMAT_VERSION:
        raise ValueError(f"formato desconhecido: {manifest.get('format')}")

    config = AutoConfig.from_pretrained(str(out), trust_remote_code=trust_remote_code)
    model = AutoModelForCausalLM.from_config(config, trust_remote_code=trust_remote_code)

    base = load_file(str(out / "base.safetensors"))
    base.pop(_EMPTY_KEY, None)
    missing, unexpected = model.load_state_dict(base, strict=False)
    if unexpected:
        raise RuntimeError(f"chaves inesperadas na base: {unexpected[:5]}")
    factors = load_file(str(out / "factors.safetensors"))
    factors.pop(_EMPTY_KEY, None)

    by_layer: dict[int, list[dict]] = {}
    for entry in manifest["layers"]:
        by_layer.setdefault(int(entry["layer"]), []).append(entry)

    for layer, entries in by_layer.items():
        block = model.get_submodule(entries[0]["block"])
        if entries[0]["fused"]:
            experts_mod = block.experts
            cls = type(experts_mod)
            new_experts = cls(model.config)
            for entry in entries:
                proj = entry["proj"]
                original = getattr(new_experts, proj)
                E = int(entry["num_experts"])
                tensor = torch.empty((E, *original.shape[1:]), dtype=original.dtype)
                for e in range(E):
                    er = entry["experts"][str(e)]
                    if er["kind"] == "lowrank":
                        W = factors[er["A"]].float() @ factors[er["B"]].float()
                    else:
                        W = factors[er["T"]].float()
                    if tuple(W.shape) != tuple(original.shape[1:]):
                        raise RuntimeError(
                            f"shape incompatível em {entry['block']}.{proj} expert {e}: "
                            f"{tuple(W.shape)} vs {tuple(original.shape[1:])}"
                        )
                    tensor[e] = W.to(tensor.dtype)
                setattr(new_experts, proj, nn.Parameter(tensor))
            block.experts = new_experts
        else:
            experts_mod = block.experts
            for entry in entries:
                proj_path = entry["proj"]
                for e_str, er in entry["experts"].items():
                    e = int(e_str)
                    expert = experts_mod[e]
                    if er["kind"] == "lowrank":
                        W = factors[er["A"]].float() @ factors[er["B"]].float()
                    else:
                        W = factors[er["T"]].float()
                    _set_submodule_weight(expert, f"{proj_path}.weight", W)

    model.eval()
    model.to(device)
    return model


def rebuild_factorized_as_dense(ckpt_dir: str | Path, out_dir: str | Path,
                                tokenizer=None, device: str = "cpu") -> Path:
    """Converte um checkpoint fatorizado em checkpoint HF denso."""
    model = materialize_factorized_model(ckpt_dir, device=device)
    return export_dense_checkpoint(model, out_dir, tokenizer=tokenizer)
