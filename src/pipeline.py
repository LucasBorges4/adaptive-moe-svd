"""Pipeline completo do Adaptive MoE-SVD Lab (AMCL).

Fases:
  1. Discovery    — inspect_model + estimate_memory
  2. Calibration  — estatísticas de ativação e roteamento
  3. Analysis     — weight scanner, redundância, Fisher, ablation (opcional)
  4. MoE-SVD      — sensibilidade, rank plan, SVD ponderada, sharing de V
  5. Validation   — perplexidade, velocidade, tamanho, quality gate
  6. Export       — checkpoint fatorizado + relatório

Uso:
    python -m src.pipeline --config configs/default.yaml
    python -m src.pipeline --config configs/default.yaml --phase inspect
    python -m src.pipeline --config configs/default.yaml --targets 20,30
    python -m src.pipeline --config configs/default.yaml --resume
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import logging
import math
import re
import resource
import time
from pathlib import Path
from typing import Any

import torch
import yaml

from src.analysis.importance_estimator import (
    ImportanceReport, ablation_scores, combine_importance, empirical_fisher_scores,
)
from src.analysis.redundancy_detector import detect_redundancy
from src.analysis.weight_scanner import scan_model
from src.calibration.activation_collector import (
    ActivationCollector, ActivationCollectorConfig,
)
from src.calibration.dataset_loader import build_samples
from src.calibration.expert_router_stats import RouterStats, RouterStatsCollector
from src.compression.activation_svd import ActivationSVD, weighted_reconstruction_error
from src.compression.expert_trimming import TrimmingPlan, apply_trimming, plan_trimming
from src.compression.matrix_sharing import FactorEntry, share_right_factors
from src.compression.rank_selector import plan_ranks
from src.compression.sensitivity import SensitivityReport, compute_sensitivity
from src.discovery.memory_estimator import estimate_memory
from src.discovery.model_inspector import (
    MoEModelSpec, get_expert_weight, inspect_model,
)
from src.evaluation.comparison import ExperimentResult, decide_acceptance, write_reports
from src.evaluation.perplexity import compute_perplexity
from src.evaluation.speed_benchmark import benchmark_forward, benchmark_generation
from src.export.factorized_checkpoint import (
    load_factorized_checkpoint, save_factorized_checkpoint,
)

log = logging.getLogger("amcl")

_DTYPE_MAP = {
    "float16": torch.float16, "fp16": torch.float16,
    "bfloat16": torch.bfloat16, "bf16": torch.bfloat16,
    "float32": torch.float32, "fp32": torch.float32,
}


def load_config(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg or {}


def slugify(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "_", text).strip("_").lower()


def peak_ram_gb() -> float:
    """Pico de RSS do processo (ru_maxrss em KB no Linux)."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)


def model_weight_bytes(model: torch.nn.Module) -> int:
    seen: set[int] = set()
    total = 0
    for p in model.parameters():
        ptr = int(p.data_ptr())
        if ptr != 0 and ptr in seen:
            continue
        if ptr != 0:
            seen.add(ptr)
        total += p.numel() * p.element_size()
    return total


class AMCLPipeline:
    def __init__(self, cfg: dict, run_name: str | None = None, resume: bool = False):
        self.cfg = cfg
        self.model_cfg = cfg.get("model", {})
        model_id = self.model_cfg.get("id", "unknown")
        self.run_name = run_name or slugify(model_id.split("/")[-1])
        self.resume = resume
        self.device = str(cfg.get("hardware", {}).get("device", "cpu"))
        self.dtype_name = str(self.model_cfg.get("dtype", "float32"))
        self.dtype = _DTYPE_MAP.get(self.dtype_name, torch.float32)

        out_cfg = cfg.get("output", {})
        self.results_dir = Path(out_cfg.get("dir", "results")) / self.run_name
        self.ckpt_dir = Path(out_cfg.get("checkpoints_dir", "checkpoints")) / self.run_name
        self.logs_dir = Path(out_cfg.get("logs_dir", "logs")) / self.run_name
        for d in (self.results_dir, self.ckpt_dir, self.logs_dir):
            d.mkdir(parents=True, exist_ok=True)

        self.model = None
        self.tokenizer = None
        self.spec: MoEModelSpec | None = None
        self.collector: ActivationCollector | None = None
        self.router: RouterStatsCollector | None = None
        self.sensitivity: SensitivityReport | None = None
        self.trim_info: dict = {}
        self.trim_plan: TrimmingPlan | None = None

    # ------------------------------------------------------------------
    # utilidades
    # ------------------------------------------------------------------
    def _model_path(self) -> str:
        return str(self.model_cfg.get("local_path") or self.model_cfg.get("id"))

    def _save_json(self, path: Path, obj: Any) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str),
                        encoding="utf-8")

    # ------------------------------------------------------------------
    # carga
    # ------------------------------------------------------------------
    def load_tokenizer(self):
        if self.tokenizer is not None:
            return self.tokenizer
        cal = self.cfg.get("calibration", {})
        synthetic = str(cal.get("dataset", "")) == "synthetic"
        try:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(
                self._model_path(),
                trust_remote_code=bool(self.model_cfg.get("trust_remote_code", False)),
            )
            if getattr(tok, "pad_token_id", None) is None and getattr(tok, "eos_token_id", None) is not None:
                tok.pad_token = tok.eos_token
            self.tokenizer = tok
        except Exception as exc:
            if synthetic:
                log.warning("tokenizer indisponível (%s); seguindo com dataset sintético", exc)
                self.tokenizer = None
            else:
                raise
        return self.tokenizer

    def load_model(self):
        if self.model is not None:
            return self.model
        from transformers import AutoModelForCausalLM
        kwargs = {
            "trust_remote_code": bool(self.model_cfg.get("trust_remote_code", False)),
        }
        try:
            model = AutoModelForCausalLM.from_pretrained(
                self._model_path(), dtype=self.dtype, **kwargs
            )
        except TypeError:
            model = AutoModelForCausalLM.from_pretrained(
                self._model_path(), torch_dtype=self.dtype, **kwargs
            )
        model.to(self.device)
        model.eval()
        self.model = model
        return model

    # ------------------------------------------------------------------
    # Fase 1 — Discovery
    # ------------------------------------------------------------------
    def inspect(self) -> dict:
        model = self.load_model()
        spec = inspect_model(model, model_id=str(self.model_cfg.get("id", "unknown")))
        if spec.dense:
            raise RuntimeError(
                "Modelo denso detectado (sem blocos de experts). Este laboratório "
                "comprime modelos MoE; conversão denso->MoE não faz parte do pipeline."
            )
        self.spec = spec
        mem = estimate_memory(
            spec,
            dtype_bytes=torch.tensor([], dtype=self.dtype).element_size(),
            max_ram_gb=float(self.cfg.get("hardware", {}).get("max_ram_gb", 25)),
        )
        info = {
            "spec": spec.to_dict(),
            "memory_estimate": mem.__dict__,
            "model_bytes": model_weight_bytes(model),
        }
        self._save_json(self.results_dir / "inspection.json", info)
        log.info(
            "Discovery: %s | %d camadas MoE | %d experts | top-%d | %d matrizes "
            "| %.2f GB | pico estimado %.2f GB (cabe: %s)",
            spec.architecture, len(spec.layers), spec.num_experts, spec.top_k,
            spec.expert_matrix_count(), info["model_bytes"] / 1024 ** 3,
            mem.recommended_peak_gb, mem.fits_budget,
        )
        return info

    # ------------------------------------------------------------------
    # amostras
    # ------------------------------------------------------------------
    def calibration_samples(self) -> list[dict]:
        cal = self.cfg.get("calibration", {})
        tok = self.load_tokenizer()
        return build_samples(cal, tokenizer=tok)

    def eval_samples(self) -> list[dict]:
        val = self.cfg.get("validation", {})
        cal = copy.deepcopy(self.cfg.get("calibration", {}))
        cal["samples"] = int(val.get("eval_samples", 16))
        cal["sequence_length"] = int(val.get("eval_sequence_length", 256))
        n_cal = int(self.cfg.get("calibration", {}).get("samples", 8))
        cal["start_offset_samples"] = n_cal
        tok = self.load_tokenizer()
        return build_samples(cal, tokenizer=tok)

    # ------------------------------------------------------------------
    # Baseline
    # ------------------------------------------------------------------
    def evaluate_baseline(self, eval_samples: list[dict]) -> dict:
        path = self.results_dir / "baseline.json"
        if self.resume and path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        val = self.cfg.get("validation", {})
        model = self.load_model()
        n_eval = min(len(eval_samples), int(val.get("eval_samples", 16)))
        ppl = compute_perplexity(model, eval_samples, device=self.device, max_samples=n_eval)
        samples_for_speed = eval_samples[:1]
        fwd = benchmark_forward(model, samples_for_speed, device=self.device)
        gen = benchmark_generation(
            model, eval_samples[0]["input_ids"],
            max_new_tokens=int(val.get("speed_tokens", 16)), device=self.device,
        )
        baseline = {
            "perplexity": ppl["perplexity"],
            "loss": ppl["loss"],
            "eval_tokens": ppl["tokens"],
            "forward_tokens_per_sec": fwd["forward_tokens_per_sec"],
            "generation": gen,
            "model_bytes": model_weight_bytes(model),
            "ram_peak_gb": peak_ram_gb(),
        }
        self._save_json(path, baseline)
        log.info("Baseline: ppl=%.4f | forward=%.2f tok/s | %.2f GB",
                 baseline["perplexity"], baseline["forward_tokens_per_sec"],
                 baseline["model_bytes"] / 1024 ** 3)
        return baseline

    # ------------------------------------------------------------------
    # Fase 2 — Calibration
    # ------------------------------------------------------------------
    def calibrate(self, samples: list[dict]) -> None:
        model = self.load_model()
        spec = self.spec
        cal = self.cfg.get("calibration", {})
        stats_path = self.ckpt_dir / "calibration_stats.pt"

        collector = ActivationCollector(
            model, spec,
            ActivationCollectorConfig(
                full_dim_limit=int(cal.get("covariance_full_dim_limit", 1024)),
                outlier_sigma=float(cal.get("outlier_sigma", 6.0)),
                ridge_lambda=float(cal.get("ridge_lambda", 1e-3)),
            ),
        )
        router = RouterStatsCollector(model, spec)
        if self.resume and stats_path.exists():
            state = torch.load(stats_path, map_location="cpu", weights_only=False)
            collector.load_state_dict(state["collector"])
            router.stats.load_state_dict(state["router"])
            log.info("Calibração retomada de %s", stats_path)
        else:
            collector.attach()
            router.attach()
            t0 = time.perf_counter()
            try:
                model.eval()
                with torch.no_grad():
                    for s in samples:
                        model(input_ids=s["input_ids"].to(self.device), use_cache=False)
            finally:
                collector.detach()
                router.detach()
            log.info("Calibração concluída: %d amostras em %.1fs",
                     len(samples), time.perf_counter() - t0)
            torch.save({
                "collector": collector.state_dict(),
                "router": router.stats.state_dict(),
                "spec": spec.to_dict(),
            }, stats_path)

        self.collector = collector
        self.router = router

        # relatório de calibração
        cal_report = {
            "activation_matrices": len(collector.stats),
            "router": router.stats.summary(),
        }
        self._save_json(self.results_dir / "calibration_report.json", cal_report)

    # ------------------------------------------------------------------
    # Fase 3 — Analysis (opções de pesquisa)
    # ------------------------------------------------------------------
    def run_analysis(self, eval_samples: list[dict]) -> dict:
        model = self.load_model()
        spec = self.spec
        acfg = self.cfg.get("analysis", {}) or {}
        layers = acfg.get("layers")
        log.info("Analysis: weight scanner...")
        scan = scan_model(
            model, spec, layers=layers,
            max_experts_per_layer=int(acfg.get("max_experts_per_layer", 4)),
            seed=int(acfg.get("seed", 42)),
        )
        log.info("Analysis: detector de redundância...")
        redund = detect_redundancy(
            model, spec,
            threshold=float(acfg.get("redundancy_threshold", 0.95)),
            layers=layers,
        )
        report = ImportanceReport()
        n_fisher = int(acfg.get("fisher_samples", 4))
        if n_fisher > 0:
            log.info("Analysis: Fisher empírico (%d amostras)...", n_fisher)
            report.fisher = empirical_fisher_scores(
                model, spec, eval_samples, device=self.device,
                max_samples=n_fisher, layers=layers,
            )
        n_ablation = int(acfg.get("ablation_samples", 0))
        if n_ablation > 0:
            abl_layers = acfg.get("ablation_layers")
            if abl_layers is None:
                abl_layers = [spec.layers[0].layer]
            n_exp = int(acfg.get("ablation_experts_per_layer", 1))
            top_experts: dict[int, list[int]] = {}
            for l in abl_layers:
                ls = next((x for x in spec.layers if x.layer == l), None)
                if ls is None:
                    continue
                if self.router and l in self.router.stats.counts:
                    order = torch.argsort(self.router.stats.counts[l], descending=True).tolist()
                else:
                    order = list(range(ls.num_experts))
                top_experts[l] = order[:max(1, n_exp)]
            log.info("Analysis: ablation em %s...", top_experts)
            report.ablation = ablation_scores(
                model, spec, eval_samples[:n_ablation], device=self.device,
                layers=abl_layers, experts=top_experts,
            )
        if self.router is not None:
            combine_importance(
                report,
                {ls.layer: ls.num_experts for ls in spec.layers},
                router_stats=self.router.stats,
            )
        report.meta = {
            "layers": layers,
            "fisher_samples": n_fisher,
            "ablation_samples": n_ablation,
        }
        payload = {
            "weight_scan": scan,
            "redundancy": redund,
            "importance": report.to_dict(),
        }
        self._save_json(self.results_dir / "analysis.json", payload)
        return payload

    # ------------------------------------------------------------------
    # Trimming opcional (REAP-like) — após calibração
    # ------------------------------------------------------------------
    def maybe_trim(self) -> None:
        tcfg = self.cfg.get("compression", {}).get("expert_trimming", {}) or {}
        if not tcfg.get("enabled", False):
            return
        model, spec = self.model, self.spec
        keep_ratio = float(tcfg.get("keep_ratio", 0.75))
        min_exp = int(tcfg.get("min_experts_per_layer", 2))
        plan = plan_trimming(model, spec, self.router.stats,
                             keep_ratio=keep_ratio, min_experts=min_exp)
        new_spec = apply_trimming(model, spec, plan)

        # remapeia estatísticas de ativação (expert antigo -> novo índice)
        new_stats = {}
        for (layer, proj, e), st in self.collector.stats.items():
            keep = plan.keep.get(layer)
            if keep is not None and e in keep:
                new_stats[(layer, proj, keep.index(e))] = st
        self.collector.stats = new_stats
        self.collector.spec = new_spec

        # remapeia router stats
        rs = self.router.stats
        new_rs = RouterStats()
        for layer, keep in plan.keep.items():
            if layer not in rs.counts:
                continue
            idx = torch.tensor(keep, dtype=torch.long)
            new_rs.counts[layer] = rs.counts[layer][idx].clone()
            new_rs.weight_sums[layer] = rs.weight_sums[layer][idx].clone()
            new_rs.total_tokens[layer] = rs.total_tokens[layer]
            if layer in rs.domain_counts:
                new_rs.domain_counts[layer] = {
                    d: t[idx].clone() for d, t in rs.domain_counts[layer].items()
                }
        self.router.stats = new_rs
        self.router.spec = new_spec
        self.trim_plan = plan
        self.trim_info = {str(l): keep for l, keep in plan.keep.items()}
        self.spec = new_spec
        self._save_json(self.results_dir / "trimming_plan.json", {
            "plan": plan.to_dict(), "new_spec": new_spec.to_dict(),
        })
        log.info("Trimming aplicado: %s", self.trim_info)

    # ------------------------------------------------------------------
    # Fase 4 — compressão por camada
    # ------------------------------------------------------------------
    def _target_tag(self, target: float) -> str:
        return f"target_{int(round(target * 100)):02d}"

    def _compress_layer(self, ls, plan, target_tag: str) -> dict:
        model = self.model
        ccfg = self.cfg.get("compression", {})
        use_act = bool(ccfg.get("activation_weighting", True))
        share_v = bool(ccfg.get("share_v_matrix", True))
        top_k_u = int(ccfg.get("top_k_u", 2))
        skipped = set(plan.skipped)
        svd_engine = ActivationSVD(use_activation_weighting=use_act)

        sens_by_expert: dict[int, float] = {}
        if self.sensitivity is not None:
            for es in self.sensitivity.experts:
                if es.layer == ls.layer:
                    sens_by_expert[es.expert] = es.score
        freq = (self.router.stats.frequencies(ls.layer).tolist()
                if self.router and ls.layer in self.router.stats.counts else None)

        records: dict[str, dict[int, dict]] = {}
        errors: dict[str, float] = {}
        sharing_info: dict[str, dict] = {}
        projs = sorted({m.proj for m in ls.matrices})
        t_svd = 0.0

        for proj in projs:
            mats = [m for m in ls.matrices if m.proj == proj]
            proj_records: dict[int, dict] = {}
            entries: list[FactorEntry] = []
            raw: dict[str, tuple] = {}
            for m in mats:
                W = get_expert_weight(model, m).detach().float().cpu()
                if m.key in skipped or m.key not in plan.ranks:
                    proj_records[m.expert] = {"kind": "dense", "W": W}
                    continue
                cov = None
                if use_act and self.collector is not None:
                    st = self.collector.stats.get((ls.layer, proj, m.expert))
                    if st is not None:
                        cov = st.covariance()
                t0 = time.perf_counter()
                r = int(plan.ranks[m.key])
                fit = svd_engine.fit(W, cov, rank=r)
                trunc = fit.truncated(r)
                t_svd += time.perf_counter() - t0
                err = weighted_reconstruction_error(W, trunc.A, trunc.B, cov)
                imp = sens_by_expert.get(m.expert, 0.0)
                if imp <= 0 and freq is not None:
                    imp = float(freq[m.expert])
                entries.append(FactorEntry(
                    key=m.key, layer=ls.layer, proj=proj, expert=m.expert,
                    W=W, A=trunc.A, B=trunc.B, importance=imp,
                ))
                raw[m.key] = (W, cov, err)

            if entries:
                t0 = time.perf_counter()
                share_report = share_right_factors(
                    entries, top_k_u=top_k_u, share_v=share_v
                )
                t_svd += time.perf_counter() - t0
                sharing_info[proj] = share_report.to_dict()
                n_clusters = share_report.n_clusters.get((ls.layer, proj), len(entries))
                # cid estável por expert (para deduplicação após checkpoint)
                cid_by_key = share_report.assignments
                cid_names = {}
                for key, cid in cid_by_key.items():
                    cid_names[cid] = f"c{len(cid_names)}"
                for entry in entries:
                    cid = cid_by_key[entry.key]
                    A = share_report.new_A[entry.key]
                    B = share_report.shared_B[cid]
                    proj_records[entry.expert] = {
                        "kind": "lowrank", "A": A, "B": B,
                        "cid": cid_names[cid],
                    }
                all_errors = [
                    weighted_reconstruction_error(
                        raw[e.key][0], share_report.new_A[e.key],
                        share_report.shared_B[cid_by_key[e.key]], raw[e.key][1]
                    ) for e in entries
                ]
                errors[proj] = sum(all_errors) / len(all_errors)
                sharing_info[proj]["n_clusters"] = n_clusters
            records[proj] = proj_records

        return {"records": records, "errors": errors,
                "sharing": sharing_info, "svd_seconds": t_svd}

    def compress_target(self, target: float, resume: bool | None = None) -> dict:
        """Executa (ou retoma) a compressão para uma meta; devolve info do plano."""
        resume = self.resume if resume is None else resume
        model, spec = self.model, self.spec
        ccfg = self.cfg.get("compression", {})
        tag = self._target_tag(target)
        target_ckpt_dir = self.ckpt_dir / tag
        target_ckpt_dir.mkdir(parents=True, exist_ok=True)
        final_dir = self.results_dir / tag / "checkpoint"
        plan_meta_path = target_ckpt_dir / "plan.json"

        if final_dir.exists() and (final_dir / "manifest.json").exists():
            manifest = json.loads((final_dir / "manifest.json").read_text(encoding="utf-8"))
            plan_info = (json.loads(plan_meta_path.read_text(encoding="utf-8"))
                         if plan_meta_path.exists() else {})
            log.info("[%s] checkpoint já existe; pulando compressão", tag)
            return {"checkpoint_dir": str(final_dir), "manifest": manifest,
                    "plan": plan_info, "decomposition_time_s":
                        plan_info.get("decomposition_time_s", 0.0),
                    "sharing": plan_info.get("sharing", {}),
                    "errors": plan_info.get("errors", {}),
                    "target": target}

        layer_weights = (self.sensitivity.layer_weights
                         if self.sensitivity is not None else {})
        t_plan = time.perf_counter()
        plan = plan_ranks(
            spec, target_reduction=target,
            min_rank=int(ccfg.get("min_rank", 32)),
            max_rank=int(ccfg.get("max_rank", 512)),
            layer_weights=layer_weights,
            share_v=bool(ccfg.get("share_v_matrix", True)),
            top_k_u=int(ccfg.get("top_k_u", 2)),
            selective_decomposition=bool(ccfg.get("selective_decomposition", True)),
        )
        log.info(
            "[%s] plano: redução alvo %.0f%% -> estimada %.1f%% (%s), alpha=%.3f",
            tag, target * 100, plan.achieved_reduction * 100,
            "ok" if plan.reachable else "INALCANÇÁVEL", plan.alpha,
        )
        if plan.reachable and plan.achieved_reduction > target + 0.03:
            log.warning(
                "[%s] overshoot: com max_rank=%s e share_v este alvo exige no mínimo "
                "%.1f%% de redução. Aumente max_rank (ex.: 1536) ou desligue "
                "share_v_matrix para obter metas mais graduais.",
                tag, ccfg.get("max_rank"), plan.achieved_reduction * 100,
            )

        records: dict[tuple[int, str], dict[int, dict]] = {}
        errors: dict[str, float] = {}
        sharing: dict[str, dict] = {}
        decomp_total = 0.0

        for ls in spec.layers:
            layer_path = target_ckpt_dir / f"layer_{ls.layer:03d}.pt"
            if resume and layer_path.exists():
                payload = torch.load(layer_path, map_location="cpu", weights_only=False)
                for proj, exp_recs in payload["records"].items():
                    records[(ls.layer, proj)] = exp_recs
                for proj, err in payload.get("errors", {}).items():
                    errors[f"{ls.layer}|{proj}"] = err
                for proj, sh in payload.get("sharing", {}).items():
                    sharing[f"{ls.layer}|{proj}"] = sh
                decomp_total += float(payload.get("svd_seconds", 0.0))
                log.info("[%s] camada %d retomada do checkpoint", tag, ls.layer)
                continue

            payload = self._compress_layer(ls, plan, tag)
            for proj, exp_recs in payload["records"].items():
                records[(ls.layer, proj)] = exp_recs
            for proj, err in payload["errors"].items():
                errors[f"{ls.layer}|{proj}"] = err
            for proj, sh in payload["sharing"].items():
                sharing[f"{ls.layer}|{proj}"] = sh
            decomp_total += payload["svd_seconds"]
            torch.save(payload, layer_path)
            log.info("[%s] camada %d comprimida (%.2fs)",
                     tag, ls.layer, payload["svd_seconds"])

        manifest = save_factorized_checkpoint(
            model, spec, records, final_dir,
            tokenizer=self.tokenizer,
            metadata={
                "target_reduction": target,
                "achieved_reduction": plan.achieved_reduction,
                "ranks": plan.ranks,
                "skipped": plan.skipped,
            },
        )
        plan_info = plan.to_dict()
        plan_info.update({
            "decomposition_time_s": decomp_total,
            "sharing": sharing,
            "errors": errors,
            "planning_time_s": time.perf_counter() - t_plan,
        })
        self._save_json(plan_meta_path, plan_info)
        log.info("[%s] checkpoint fatorizado salvo em %s (%.2f MB)",
                 tag, final_dir, manifest.get("total_bytes", 0) / 1024 ** 2)
        return {"checkpoint_dir": str(final_dir), "manifest": manifest,
                "plan": plan_info, "decomposition_time_s": decomp_total,
                "sharing": sharing, "errors": errors, "target": target}

    # ------------------------------------------------------------------
    # Fase 5 — validação
    # ------------------------------------------------------------------
    def validate_checkpoint(self, checkpoint_dir: str, eval_samples: list[dict],
                            baseline: dict) -> dict:
        val = self.cfg.get("validation", {})
        model = load_factorized_checkpoint(
            checkpoint_dir, device=self.device, dtype=self.dtype,
            trust_remote_code=bool(self.model_cfg.get("trust_remote_code", False)),
        )
        n_eval = min(len(eval_samples), int(val.get("eval_samples", 16)))
        ppl = compute_perplexity(model, eval_samples, device=self.device,
                                 max_samples=n_eval)
        fwd = benchmark_forward(model, eval_samples[:1], device=self.device)
        gen = benchmark_generation(
            model, eval_samples[0]["input_ids"],
            max_new_tokens=int(val.get("speed_tokens", 16)), device=self.device,
        )
        ram = peak_ram_gb()
        result = {
            "perplexity": ppl["perplexity"], "loss": ppl["loss"],
            "forward_tokens_per_sec": fwd["forward_tokens_per_sec"],
            "generation": gen, "ram_peak_gb": ram,
        }
        del model
        gc.collect()
        return result

    # ------------------------------------------------------------------
    # execução completa
    # ------------------------------------------------------------------
    def run(self, phase: str = "all") -> dict:
        info = self.inspect()
        if phase == "inspect":
            return info

        cal_samples = self.calibration_samples()
        eval_samples = self.eval_samples()
        log.info("Amostras: %d calibração, %d avaliação", len(cal_samples), len(eval_samples))

        need_baseline = phase in ("all",) and bool(
            self.cfg.get("validation", {}).get("compare_original", True)
        )
        baseline = self.evaluate_baseline(eval_samples) if need_baseline else {}
        if not baseline and (self.results_dir / "baseline.json").exists():
            baseline = json.loads((self.results_dir / "baseline.json").read_text(encoding="utf-8"))

        self.calibrate(cal_samples)
        self.maybe_trim()

        self.sensitivity = compute_sensitivity(
            self.model, self.spec, self.router.stats,
            activation_collector=self.collector,
            rank_power=float(self.cfg.get("compression", {}).get(
                "sensitivity_rank_power", 1.0)),
            max_experts_per_layer=int(self.cfg.get("compression", {}).get(
                "sensitivity_max_experts_per_layer", 4)),
            layers=None,
        )
        sens_payload = {
            "summary": {
                "layer_scores": self.sensitivity.layer_scores,
                "layer_weights": self.sensitivity.layer_weights,
                "top_experts": sorted(
                    (e.__dict__ for e in self.sensitivity.experts),
                    key=lambda x: x["score"], reverse=True,
                )[:20],
            },
            "full": self.sensitivity.to_dict(),
        }
        self._save_json(self.results_dir / "sensitivity.json", sens_payload)

        if phase == "calibrate":
            return {"phase": "calibrate", "sensitivity": sens_payload["summary"]}

        acfg = self.cfg.get("analysis", {}) or {}
        analysis = None
        if acfg.get("enabled", False) or phase == "analyze":
            analysis = self.run_analysis(eval_samples)
            if phase == "analyze":
                return {"phase": "analyze", "analysis_summary": {
                    "weight_scan": analysis["weight_scan"]["summary"],
                    "importance_meta": analysis["importance"]["meta"],
                }}

        if phase != "all":
            return {"phase": phase, "message": "fase concluída"}

        targets = self.cfg.get("compression", {}).get("targets", [0.2])
        val_cfg = self.cfg.get("validation", {})
        results: list[ExperimentResult] = []

        for target in targets:
            target = float(target)
            tag = self._target_tag(target)
            log.info("===== Experimento %s (redução %.0f%%) =====", tag, target * 100)
            wall0 = time.perf_counter()
            comp = self.compress_target(target)
            wall = time.perf_counter() - wall0
            plan_info = comp["plan"]
            manifest = comp["manifest"]
            ckpt_dir = comp["checkpoint_dir"]

            # valida sempre que possível (mesmo com checkpoint existente)
            eval_res = None
            try:
                eval_res = self.validate_checkpoint(ckpt_dir, eval_samples, baseline)
            except Exception as exc:
                log.exception("Falha ao validar checkpoint %s: %s", ckpt_dir, exc)

            pc = manifest.get("param_counts", {})
            res = ExperimentResult(
                target_reduction=target,
                checkpoint_dir=ckpt_dir,
                reachable=bool(plan_info.get("reachable", True)),
                achieved_reduction=float(plan_info.get("achieved_reduction", 0.0)),
                original_model_bytes=int(baseline.get("model_bytes", 0)),
                compressed_model_bytes=int(manifest.get("total_bytes", 0)),
                original_expert_params=int(plan_info.get("original_expert_params", 0)),
                compressed_expert_params=int(pc.get("compressed", 0) + pc.get("dense_kept", 0)),
                ram_peak_gb=float(eval_res["ram_peak_gb"]) if eval_res else 0.0,
                decomposition_time_s=float(comp.get("decomposition_time_s", 0.0)),
                compression_wall_time_s=wall,
                ppl_original=baseline.get("perplexity"),
                ppl_compressed=eval_res["perplexity"] if eval_res else None,
                speed_original_tps=baseline.get("forward_tokens_per_sec"),
                speed_compressed_tps=eval_res["forward_tokens_per_sec"] if eval_res else None,
                quality_tests={
                    "generation_original": baseline.get("generation"),
                    "generation_compressed": eval_res["generation"] if eval_res else None,
                },
                ranks_per_layer=self._ranks_summary(plan_info.get("ranks", {}), manifest),
                experts_preserved=self._expert_counts(manifest, "dense"),
                experts_modified=self._expert_counts(manifest, "lowrank"),
                experts_trimmed=self.trim_info,
                layer_errors=comp.get("errors", {}),
                sharing=self._sharing_summary(comp.get("sharing", {})),
            )
            decide_acceptance(
                res,
                max_ppl_increase=float(val_cfg.get("max_perplexity_increase", 0.10)),
                reject_invalid=bool(val_cfg.get("reject_invalid_models", True)),
            )
            if eval_res is None:
                res.accepted = False
                res.rejection_reason = (res.rejection_reason + "; validação falhou").strip("; ")
            results.append(res)
            self._save_json(Path(ckpt_dir).parent / "report.json", res.to_dict())
            log.info("[%s] aceito=%s | ppl %.3f -> %.3f | %.2f -> %.2f tok/s | %s",
                     tag, res.accepted, res.ppl_original or float("nan"),
                     res.ppl_compressed or float("nan"),
                     res.speed_original_tps or float("nan"),
                     res.speed_compressed_tps or float("nan"),
                     res.rejection_reason or "ok")

        payload = write_reports(results, self.results_dir, baseline=baseline)
        # libera memória entre execuções não é necessário (modelo reutilizado)
        log.info("Relatórios escritos em %s", self.results_dir)
        return payload

    @staticmethod
    def _ranks_summary(ranks: dict, manifest: dict) -> dict:
        """Agrupa ranks por camada/projeção."""
        out: dict[str, dict] = {}
        for entry in manifest.get("layers", []):
            key = f"{entry['layer']}|{entry['proj']}"
            rs = []
            for er in entry["experts"].values():
                if er["kind"] == "lowrank":
                    rs.append(int(er["rank"]))
            if rs:
                out[key] = {
                    "mean": sum(rs) / len(rs), "min": min(rs), "max": max(rs),
                    "n": len(rs),
                }
        return out

    @staticmethod
    def _expert_counts(manifest: dict, kind: str) -> dict:
        out: dict[str, int] = {}
        for entry in manifest.get("layers", []):
            key = f"{entry['layer']}|{entry['proj']}"
            out[key] = sum(1 for er in entry["experts"].values() if er["kind"] == kind)
        return out

    @staticmethod
    def _sharing_summary(sharing: dict) -> dict:
        out = {}
        for key, sh in sharing.items():
            if isinstance(sh, dict):
                out[key] = {"n_clusters": sh.get("n_clusters")}
        return out


# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------
def _parse_targets(text: str) -> list[float]:
    vals = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        v = float(part)
        vals.append(v / 100.0 if v > 1.0 else v)
    return vals


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="amcl", description="Adaptive MoE-SVD Lab — pipeline de compressão MoE"
    )
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--phase", default="all",
                        choices=["all", "inspect", "calibrate", "analyze"])
    parser.add_argument("--targets", default=None,
                        help="ex.: 20,30,40 (porcentagem) ou 0.2,0.3")
    parser.add_argument("--model-id", default=None)
    parser.add_argument("--local-path", default=None)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, str(args.log_level).upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    cfg = load_config(args.config)
    if args.model_id:
        cfg.setdefault("model", {})["id"] = args.model_id
        cfg["model"]["local_path"] = None
    if args.local_path:
        cfg.setdefault("model", {})["local_path"] = args.local_path
    if args.targets:
        cfg.setdefault("compression", {})["targets"] = _parse_targets(args.targets)

    pipe = AMCLPipeline(cfg, run_name=args.run_name, resume=args.resume)
    log_file = pipe.logs_dir / f"{args.phase}.log"
    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
    logging.getLogger().addHandler(fh)

    result = pipe.run(phase=args.phase)
    if args.phase == "all":
        accepted = result.get("accepted", [])
        best = result.get("best")
        print(json.dumps({
            "run": pipe.run_name,
            "experiments": len(result.get("experiments", [])),
            "accepted": [e["target_reduction"] for e in accepted],
            "best_checkpoint": best["checkpoint_dir"] if best else None,
            "report": str(pipe.results_dir / "report.md"),
        }, indent=2, ensure_ascii=False, default=str))
    else:
        print(json.dumps(result, indent=2, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
