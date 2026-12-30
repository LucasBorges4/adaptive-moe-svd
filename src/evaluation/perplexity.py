"""Perplexidade em CPU (avaliação causal LM)."""
from __future__ import annotations

import math

import torch


@torch.no_grad()
def compute_perplexity(model: torch.nn.Module, samples: list[dict],
                       device: str = "cpu", max_samples: int | None = None) -> dict:
    """Perplexidade média ponderada por tokens."""
    model.eval()
    use = samples if max_samples is None else samples[:max_samples]
    total_loss = 0.0
    total_tokens = 0
    per_sample = []
    for s in use:
        ids = s["input_ids"].to(device)
        out = model(input_ids=ids, labels=ids, use_cache=False)
        loss = float(out.loss)
        n = int(ids.numel())
        total_loss += loss * n
        total_tokens += n
        per_sample.append(loss)
    if total_tokens == 0:
        return {"perplexity": float("nan"), "loss": float("nan"), "tokens": 0,
                "samples": 0}
    mean_loss = total_loss / total_tokens
    return {
        "perplexity": math.exp(mean_loss),
        "loss": mean_loss,
        "tokens": total_tokens,
        "samples": len(use),
    }


@torch.no_grad()
def token_nll_on_samples(model: torch.nn.Module, samples: list[dict],
                         device: str = "cpu") -> float:
    res = compute_perplexity(model, samples, device=device)
    return float(res["loss"])
