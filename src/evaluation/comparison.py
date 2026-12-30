"""Relatórios e decisão de aceitação dos experimentos."""
from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class ExperimentResult:
    target_reduction: float
    checkpoint_dir: str = ""
    reachable: bool = True
    accepted: bool = False
    rejection_reason: str = ""

    # tamanho
    original_model_bytes: int = 0
    compressed_model_bytes: int = 0
    original_expert_params: int = 0
    compressed_expert_params: int = 0
    achieved_reduction: float = 0.0

    # custo
    ram_peak_gb: float = 0.0
    decomposition_time_s: float = 0.0
    compression_wall_time_s: float = 0.0

    # qualidade
    ppl_original: float | None = None
    ppl_compressed: float | None = None
    ppl_increase_relative: float | None = None
    ppl_increase_pct: float | None = None
    speed_original_tps: float | None = None
    speed_compressed_tps: float | None = None
    quality_tests: dict = field(default_factory=dict)

    # estrutura
    ranks_per_layer: dict = field(default_factory=dict)
    experts_preserved: dict = field(default_factory=dict)
    experts_modified: dict = field(default_factory=dict)
    experts_trimmed: dict = field(default_factory=dict)
    layer_errors: dict = field(default_factory=dict)
    sharing: dict = field(default_factory=dict)
    notes: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def decide_acceptance(result: ExperimentResult, max_ppl_increase: float = 0.10,
                      reject_invalid: bool = True) -> ExperimentResult:
    """Aplica quality gate: rejeita se perplexidade subir além do limite."""
    reasons = []
    if not result.reachable:
        reasons.append("meta de redução não atingível com min_rank/max_rank")
    if result.ppl_original is not None and result.ppl_compressed is not None:
        if result.ppl_original > 0:
            rel = (result.ppl_compressed - result.ppl_original) / result.ppl_original
            result.ppl_increase_relative = rel
            result.ppl_increase_pct = rel * 100.0
            if rel > max_ppl_increase:
                reasons.append(
                    f"perplexidade aumentou {rel * 100:.2f}% > {max_ppl_increase * 100:.2f}%"
                )
    else:
        reasons.append("perplexidade não medida")
    result.accepted = len(reasons) == 0
    result.rejection_reason = "; ".join(reasons)
    if not reject_invalid and not result.reachable:
        # mantém rejeitado por segurança; flag existe para documentar política
        pass
    return result


def _fmt_float(v, nd=3):
    if v is None:
        return ""
    try:
        return f"{float(v):.{nd}f}"
    except (TypeError, ValueError):
        return str(v)


def write_reports(results: list[ExperimentResult], out_dir: str | Path,
                  baseline: dict | None = None) -> dict:
    """Escreve report.json, report.csv e report.md; devolve resumo."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    payload = {
        "baseline": baseline or {},
        "experiments": [r.to_dict() for r in results],
        "accepted": [r.to_dict() for r in results if r.accepted],
        "best": None,
    }
    accepted = [r for r in results if r.accepted]
    if accepted:
        # melhor = maior redução alcançada entre os aceitos
        best = max(accepted, key=lambda r: r.achieved_reduction)
        payload["best"] = best.to_dict()

    (out / "report.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )

    csv_cols = [
        "target_reduction", "achieved_reduction", "reachable", "accepted",
        "rejection_reason", "original_model_bytes", "compressed_model_bytes",
        "original_expert_params", "compressed_expert_params", "ram_peak_gb",
        "decomposition_time_s", "compression_wall_time_s",
        "ppl_original", "ppl_compressed", "ppl_increase_pct",
        "speed_original_tps", "speed_compressed_tps", "checkpoint_dir",
    ]
    with (out / "report.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=csv_cols, extrasaction="ignore")
        w.writeheader()
        for r in results:
            d = r.to_dict()
            w.writerow({k: d.get(k) for k in csv_cols})

    lines = [
        "# Adaptive MoE-SVD Lab — Relatório de Experimentos",
        "",
        "| Meta | Redução | Aceito | Tam. original | Tam. comprimido | "
        "PPL orig. | PPL compr. | Δ PPL | tok/s orig. | tok/s compr. | RAM pico (GB) |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        lines.append(
            f"| {r.target_reduction * 100:.0f}% | {r.achieved_reduction * 100:.1f}% | "
            f"{'sim' if r.accepted else 'não'} | "
            f"{r.original_model_bytes / 1024 ** 3:.2f} GB | "
            f"{r.compressed_model_bytes / 1024 ** 3:.2f} GB | "
            f"{_fmt_float(r.ppl_original, 3)} | {_fmt_float(r.ppl_compressed, 3)} | "
            f"{_fmt_float(r.ppl_increase_pct, 2)}% | "
            f"{_fmt_float(r.speed_original_tps, 2)} | "
            f"{_fmt_float(r.speed_compressed_tps, 2)} | "
            f"{r.ram_peak_gb:.2f} |"
        )
    best = payload["best"]
    lines += ["", f"**Melhor candidato:** {best['checkpoint_dir'] if best else 'nenhum'}"]
    if baseline:
        lines += ["", "## Baseline (modelo original)", "",
                  f"- Tamanho: {baseline.get('model_bytes', 0) / 1024 ** 3:.2f} GB",
                  f"- Perplexidade: {_fmt_float(baseline.get('perplexity'), 3)}",
                  f"- Forward tok/s: {_fmt_float(baseline.get('forward_tokens_per_sec'), 2)}",
                  f"- RAM pico: {_fmt_float(baseline.get('ram_peak_gb'), 2)} GB"]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return payload
