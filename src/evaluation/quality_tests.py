"""Testes de qualidade: NLL em amostras e integração opcional com lm-eval."""
from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import torch

from src.evaluation.perplexity import compute_perplexity


@torch.no_grad()
def generate_completions(model: torch.nn.Module, tokenizer, prompts: list[str],
                         max_new_tokens: int = 16, device: str = "cpu") -> list[dict]:
    model.eval()
    results = []
    for prompt in prompts:
        if tokenizer is None:
            results.append({"prompt": prompt, "completion": None,
                            "error": "tokenizer ausente"})
            continue
        try:
            enc = tokenizer(prompt, return_tensors="pt")
            ids = enc["input_ids"].to(device)
            out = model.generate(
                ids, max_new_tokens=max_new_tokens, do_sample=False,
                pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None
                else tokenizer.eos_token_id,
            )
            text = tokenizer.decode(out[0, ids.shape[-1]:], skip_special_tokens=True)
            results.append({"prompt": prompt, "completion": text})
        except Exception as exc:
            results.append({"prompt": prompt, "completion": None,
                            "error": str(exc)[:300]})
    return results


def run_quality_tests(model, tokenizer, eval_samples: list[dict],
                      device: str = "cpu", prompts: list[str] | None = None) -> dict:
    ppl = compute_perplexity(model, eval_samples, device=device)
    out = {
        "eval_loss": ppl["loss"],
        "eval_perplexity": ppl["perplexity"],
        "eval_tokens": ppl["tokens"],
    }
    if prompts:
        out["generations"] = generate_completions(
            model, tokenizer, prompts, max_new_tokens=16, device=device
        )
    return out


def run_lm_eval(model_path: str, tasks: str = "gsm8k", limit: int = 20,
                out_dir: str | Path | None = None) -> dict:
    """Integração opcional com lm-evaluation-harness (se instalado).

    Não é executada por padrão porque exige o pacote ``lm_eval`` e modelos
    podem precisar de adaptador. Retorna dict com status.
    """
    if importlib.util.find_spec("lm_eval") is None:
        return {"status": "skipped", "reason": "pacote lm_eval não instalado"}
    cmd = [sys.executable, "-m", "lm_eval", "--model", "hf",
           "--model_args", f"pretrained={model_path}",
           "--tasks", tasks, "--limit", str(limit)]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
        return {"status": "ok" if proc.returncode == 0 else "error",
                "returncode": proc.returncode,
                "stdout_tail": proc.stdout[-1000:], "stderr_tail": proc.stderr[-1000:]}
    except Exception as exc:
        return {"status": "error", "reason": str(exc)[:300]}
