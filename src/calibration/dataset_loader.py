"""Carregamento de textos de calibração/avaliação.

Ordem de preferência:
  1. ``local_text_path`` (arquivo .txt/.jsonl, sem dependências externas)
  2. biblioteca ``datasets`` (ex.: wikitext)
  3. dataset ``synthetic`` (tokens aleatórios — apenas para testes)
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any


def _read_local_text(path: str) -> list[str]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"local_text_path não encontrado: {path}")
    if p.suffix == ".jsonl":
        out = []
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            for k in ("text", "content", "prompt"):
                if isinstance(obj, dict) and k in obj:
                    out.append(str(obj[k]))
                    break
        return out
    return [p.read_text(encoding="utf-8", errors="ignore")]


# Nomes legados sem namespace que o huggingface_hub recente rejeita
# ("Repository id must be 'namespace/name'"). Os IDs atuais do Hub são:
_DATASET_ALIASES = {
    "wikitext": "Salesforce/wikitext",
    "c4": "allenai/c4",
    "pile": "monology/pile-uncopyrighted",
    "ptb-text-only": "ptb-text-only/ptb_text_only",
}


def resolve_dataset_id(name: str) -> str:
    """Normaliza IDs legados (ex.: ``wikitext``) para ``namespace/nome``."""
    name = str(name).strip().strip("/")
    if "/" in name:
        return name
    return _DATASET_ALIASES.get(name, name)


def _read_hf_dataset(name: str, config: str | None, split: str,
                     revision: str | None = None) -> list[str]:
    try:
        from datasets import load_dataset  # type: ignore
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "pacote 'datasets' não instalado; use local_text_path ou instale "
            "'datasets' (pip install datasets)"
        ) from exc
    resolved = resolve_dataset_id(name)
    kwargs = {"split": split}
    if revision:
        kwargs["revision"] = revision
    ds = load_dataset(resolved, config, **kwargs)
    texts = []
    for row in ds:
        t = row.get("text") or row.get("content") or row.get("prompt") or ""
        if t:
            texts.append(str(t))
    if not texts:
        raise ValueError(
            f"dataset '{resolved}' (config={config!r}, split={split!r}) não "
            "retornou textos nas colunas text/content/prompt"
        )
    return texts


def build_token_stream(cfg: dict[str, Any], tokenizer=None,
                       max_tokens: int | None = None) -> list[int]:
    """Devolve um stream de tokens a partir da configuração de calibração.

    ``max_tokens`` interrompe a tokenização cedo (evita processar o corpus
    inteiro só para usar algumas amostras).
    """
    name = str(cfg.get("dataset", "wikitext"))
    if name == "synthetic":
        seed = int(cfg.get("seed", 42))
        rng = random.Random(seed)
        vocab = int(cfg.get("synthetic_vocab_size", 512))
        n = int(cfg.get("samples", 8)) * int(cfg.get("sequence_length", 32)) + 1
        return [rng.randrange(vocab) for _ in range(n)]

    local = cfg.get("local_text_path")
    if local:
        texts = _read_local_text(local)
    else:
        texts = _read_hf_dataset(
            name, cfg.get("dataset_config"), cfg.get("split", "train"),
            revision=cfg.get("dataset_revision"),
        )
    if tokenizer is None:
        raise ValueError("tokenizer é obrigatório para datasets de texto")
    if hasattr(tokenizer, "eos_token_id") and tokenizer.eos_token_id is not None:
        sep = [tokenizer.eos_token_id]
    else:
        sep = [0]
    ids: list[int] = []
    for t in texts:
        enc = tokenizer(t, add_special_tokens=False)
        cur = enc["input_ids"] if isinstance(enc, dict) else list(enc)
        ids.extend(cur)
        ids.extend(sep)
        if max_tokens is not None and len(ids) >= max_tokens:
            break
    return ids


def build_samples(cfg: dict[str, Any], tokenizer=None, max_samples: int | None = None) -> list[dict]:
    """Constrói amostras de tamanho fixo: [{"input_ids": LongTensor[1, T]}]."""
    import torch

    seq_len = int(cfg.get("sequence_length", 128))
    samples = int(cfg.get("samples", 8)) if max_samples is None else int(max_samples)
    offset_samples = int(cfg.get("start_offset_samples", 0))
    needed = (offset_samples + samples) * seq_len + 1
    stream = build_token_stream(cfg, tokenizer, max_tokens=needed)
    if len(stream) < seq_len + 1:
        raise ValueError(
            f"stream de tokens insuficiente ({len(stream)}) para sequence_length={seq_len}"
        )
    out = []
    for i in range(samples):
        start = (offset_samples + i) * seq_len
        if start + seq_len > len(stream):
            start = start % (len(stream) - seq_len)
        chunk = stream[start:start + seq_len]
        out.append({"input_ids": torch.tensor([chunk], dtype=torch.long)})
    return out


def load_calibration_samples(cfg: dict[str, Any], tokenizer=None) -> list[dict]:
    return build_samples(cfg, tokenizer=tokenizer)
