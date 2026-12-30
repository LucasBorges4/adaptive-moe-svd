"""Benchmark simples de velocidade: throughput de forward e geração greedy."""
from __future__ import annotations

import time

import torch
import torch.nn.functional as F


@torch.no_grad()
def benchmark_forward(model: torch.nn.Module, samples: list[dict], device: str = "cpu",
                      repeats: int = 1) -> dict:
    """Tokens/segundo em forward (prefill) sobre as amostras fornecidas."""
    model.eval()
    if not samples:
        return {"forward_tokens_per_sec": float("nan"), "forward_seconds": 0.0,
                "forward_tokens": 0}
    total_tokens = 0
    total_time = 0.0
    for _ in range(max(1, repeats)):
        for s in samples:
            ids = s["input_ids"].to(device)
            t0 = time.perf_counter()
            model(input_ids=ids, use_cache=False)
            total_time += time.perf_counter() - t0
            total_tokens += int(ids.numel())
    tps = total_tokens / total_time if total_time > 0 else float("nan")
    return {
        "forward_tokens_per_sec": tps,
        "forward_seconds": total_time,
        "forward_tokens": total_tokens,
    }


@torch.no_grad()
def benchmark_generation(model: torch.nn.Module, input_ids: torch.Tensor,
                         max_new_tokens: int = 16, device: str = "cpu") -> dict:
    """Velocidade de decodificação greedy (gera max_new_tokens)."""
    model.eval()
    ids = input_ids.to(device)
    if ids.dim() == 1:
        ids = ids.unsqueeze(0)
    kwargs = {"max_new_tokens": int(max_new_tokens), "do_sample": False,
              "use_cache": True}
    eos = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    if eos is not None:
        kwargs["eos_token_id"] = eos
    pad = getattr(getattr(model, "config", None), "pad_token_id", None)
    if pad is not None:
        kwargs["pad_token_id"] = pad
    t0 = time.perf_counter()
    try:
        out = model.generate(ids, **kwargs)
        elapsed = time.perf_counter() - t0
        generated = int(out.shape[-1] - ids.shape[-1])
        tps = generated / elapsed if elapsed > 0 and generated > 0 else float("nan")
        return {"generation_tokens_per_sec": tps, "generation_seconds": elapsed,
                "generated_tokens": generated}
    except Exception as exc:  # geração greedy pode falhar em modelos aleatórios
        elapsed = time.perf_counter() - t0
        return {"generation_tokens_per_sec": float("nan"),
                "generation_seconds": elapsed, "generated_tokens": 0,
                "generation_error": str(exc)[:300]}
