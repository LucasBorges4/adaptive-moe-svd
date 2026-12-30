import math

import pytest
import torch

from src.compression.activation_svd import ActivationSVD, weighted_reconstruction_error
from src.compression.matrix_sharing import FactorEntry, share_right_factors
from src.compression.rank_selector import plan_ranks
from src.discovery.model_inspector import inspect_model, get_expert_weight
from src.export.factorized_checkpoint import (
    load_factorized_checkpoint, save_factorized_checkpoint,
)


def _tiny_mixtral():
    from transformers import MixtralConfig, MixtralForCausalLM
    cfg = MixtralConfig(
        vocab_size=256, hidden_size=64, intermediate_size=96,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        num_local_experts=4, num_experts_per_tok=2,
        max_position_embeddings=128, use_cache=False,
    )
    torch.manual_seed(0)
    return MixtralForCausalLM(cfg).eval()


def _tiny_olmoe():
    from transformers import OlmoeConfig, OlmoeForCausalLM
    cfg = OlmoeConfig(
        vocab_size=256, hidden_size=64, intermediate_size=96,
        num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
        num_experts=4, num_experts_per_tok=2,
        max_position_embeddings=128, use_cache=False,
    )
    torch.manual_seed(0)
    return OlmoeForCausalLM(cfg).eval()


def test_activation_svd_full_rank_reconstructs():
    torch.manual_seed(1)
    W = torch.randn(48, 32)
    X = torch.randn(200, 32)
    C = X.T @ X / X.shape[0] + 1e-3 * torch.eye(32)
    res = ActivationSVD(True).fit(W, C)
    W_hat = res.reconstruct()
    rel = (W - W_hat).norm() / W.norm()
    assert float(rel) < 1e-4
    assert res.full_rank == min(W.shape)
    trunc = res.truncated(8)
    assert trunc.rank == 8
    err = weighted_reconstruction_error(W, trunc.A, trunc.B, C)
    assert 0.0 < err < 1.0


def _fused_records(model, spec, rank=16, cid_fn=None):
    """Gera registros lowrank para qualquer layout fundido (gate_up/down)."""
    records = {}
    for ls in spec.layers:
        for proj in sorted({m.proj for m in ls.matrices}):
            recs = {}
            for m in ls.matrices:
                if m.proj != proj:
                    continue
                W = get_expert_weight(model, m).detach().float()
                U, S, Vh = torch.linalg.svd(W, full_matrices=False)
                r = min(rank, S.numel())
                A = U[:, :r] * S[:r]
                B = Vh[:r]
                cid = cid_fn(m) if cid_fn else "c0"
                recs[m.expert] = {"kind": "lowrank", "A": A, "B": B, "cid": cid}
            records[(ls.layer, proj)] = recs
    return records


def test_inspect_mixtral_and_olmoe():
    mixtral = _tiny_mixtral()
    spec = inspect_model(mixtral, "tiny-mixtral")
    assert not spec.dense
    assert len(spec.layers) == 2
    assert spec.num_experts == 4 and spec.top_k == 2
    # transformers 5.x: MixtralExperts fundido (gate_up_proj + down_proj)
    assert spec.expert_matrix_count() == 2 * 4 * 2
    projs = {m.proj for m in spec.layers[0].matrices}
    assert projs == {"gate_up_proj", "down_proj"}
    assert all(l.fused for l in spec.layers)

    olmoe = _tiny_olmoe()
    spec_o = inspect_model(olmoe, "tiny-olmoe")
    assert not spec_o.dense
    assert len(spec_o.layers) == 1
    assert spec_o.num_experts == 4
    assert {m.proj for m in spec_o.layers[0].matrices} == {"gate_up_proj", "down_proj"}
    assert all(l.fused for l in spec_o.layers)


def test_rank_plan_respects_budget_and_bounds():
    model = _tiny_mixtral()
    spec = inspect_model(model, "tiny")
    plan = plan_ranks(spec, 0.3, min_rank=8, max_rank=48,
                      share_v=True, top_k_u=2)
    assert plan.reachable
    assert plan.achieved_reduction >= 0.29
    assert plan.achieved_reduction <= 0.33
    for k, r in plan.ranks.items():
        assert 8 <= r <= 48
    for k in plan.skipped:
        assert plan.ranks[k] == plan.full_rank[k]


def test_matrix_sharing_refits_shared_B():
    torch.manual_seed(2)
    # matrizes de posto 4 (cabe em rank 8): aproximação deve ser quase exata
    W1 = torch.randn(64, 4) @ torch.randn(4, 48)
    W2 = W1 + 1e-2 * torch.randn(64, 4) @ torch.randn(4, 48)
    entries = []
    for i, W in enumerate((W1, W2)):
        U, S, Vh = torch.linalg.svd(W, full_matrices=False)
        A = U[:, :8] * S[:8]
        B = Vh[:8]
        entries.append(FactorEntry(
            key=f"k{i}", layer=0, proj="w1", expert=i, W=W, A=A, B=B,
            importance=1.0 - 0.1 * i,
        ))
    report = share_right_factors(entries, top_k_u=1, share_v=True)
    assert report.n_clusters[(0, "w1")] == 1
    # A é re-ajustado ao B compartilhado do cluster
    for i, W in enumerate((W1, W2)):
        key = f"k{i}"
        cid = report.assignments[key]
        B_shared = report.shared_B[cid]
        A_new = report.new_A[key]
        err = (W - A_new @ B_shared).norm() / W.norm()
        assert float(err) < 0.05


def test_mixtral_factorized_roundtrip(tmp_path):
    model = _tiny_mixtral()
    spec = inspect_model(model, "tiny")
    records = _fused_records(model, spec, rank=16)

    ckpt = tmp_path / "ckpt"
    manifest = save_factorized_checkpoint(model, spec, records, ckpt)
    assert manifest["format"] == "amcl-factorized-v1"
    assert manifest["param_counts"]["compressed"] > 0

    loaded = load_factorized_checkpoint(ckpt, dtype=torch.float32)
    ids = torch.randint(0, 256, (1, 12))
    with torch.no_grad():
        logits = loaded(input_ids=ids, use_cache=False).logits
    assert logits.shape == (1, 12, 256)
    assert torch.isfinite(logits).all()

    from src.export.hf_export import materialize_factorized_model
    dense = materialize_factorized_model(ckpt, device="cpu")
    with torch.no_grad():
        logits_dense = dense(input_ids=ids, use_cache=False).logits
    assert torch.allclose(logits, logits_dense, atol=1e-4)


def test_olmoe_fused_factorized_roundtrip(tmp_path):
    model = _tiny_olmoe()
    spec = inspect_model(model, "tiny-olmoe")
    ls = spec.layers[0]
    records = _fused_records(
        model, spec, rank=24,
        cid_fn=lambda m: "c0" if m.expert % 2 == 0 else "c1",
    )

    ckpt = tmp_path / "ckpt_olmoe"
    manifest = save_factorized_checkpoint(model, spec, records, ckpt)
    # experts 0 e 2 compartilham a mesma chave B
    layer_entry = [e for e in manifest["layers"] if e["proj"] == "gate_up_proj"][0]
    assert layer_entry["experts"]["0"]["B"] == layer_entry["experts"]["2"]["B"]
    assert layer_entry["experts"]["0"]["B"] != layer_entry["experts"]["1"]["B"]

    loaded = load_factorized_checkpoint(ckpt, dtype=torch.float32)
    ids = torch.randint(0, 256, (1, 10))
    with torch.no_grad():
        logits = loaded(input_ids=ids, use_cache=False).logits
    assert logits.shape == (1, 10, 256)
    assert torch.isfinite(logits).all()

    from src.export.hf_export import materialize_factorized_model
    dense = materialize_factorized_model(ckpt, device="cpu")
    with torch.no_grad():
        logits_dense = dense(input_ids=ids, use_cache=False).logits
    assert torch.allclose(logits, logits_dense, atol=1e-4)


def test_expert_trimming_mixtral():
    from src.calibration.expert_router_stats import RouterStats
    from src.compression.expert_trimming import plan_trimming, apply_trimming

    model = _tiny_mixtral()
    spec = inspect_model(model, "tiny")
    stats = RouterStats()
    for ls in spec.layers:
        stats.update(ls.layer, ls.num_experts,
                     torch.tensor([[0, 1], [0, 1], [0, 2], [1, 3]]),
                     torch.ones(4, 2))
    plan = plan_trimming(model, spec, stats, keep_ratio=0.5, min_experts=2)
    for ls in spec.layers:
        assert len(plan.keep[ls.layer]) == 2
    new_spec = apply_trimming(model, spec, plan)
    assert new_spec.num_experts == 2
    assert new_spec.top_k == 2
    ids = torch.randint(0, 256, (1, 8))
    with torch.no_grad():
        out = model(input_ids=ids, use_cache=False)
    assert torch.isfinite(out.logits).all()
    assert out.logits.shape == (1, 8, 256)


def test_pipeline_end_to_end_mixtral(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    model = _tiny_mixtral()
    model_dir = tmp_path / "tiny-mixtral-model"
    model.save_pretrained(str(model_dir))

    cfg = {
        "model": {"id": "tiny-mixtral", "local_path": str(model_dir),
                  "format": "safetensors", "dtype": "float32"},
        "hardware": {"device": "cpu", "max_ram_gb": 25},
        "calibration": {
            "dataset": "synthetic", "synthetic_vocab_size": 256,
            "samples": 2, "sequence_length": 16, "batch_size": 1,
            "seed": 7, "covariance_full_dim_limit": 128,
            "ridge_lambda": 1e-2, "outlier_sigma": 6.0,
        },
        "compression": {
            "method": "moe_svd", "targets": [0.2, 0.4],
            "min_rank": 8, "max_rank": 48,
            "selective_decomposition": True, "activation_weighting": True,
            "sensitivity_rank_power": 1.0,
            "sensitivity_max_experts_per_layer": 4,
            "share_v_matrix": True, "trim_u_matrices": False, "top_k_u": 2,
            "expert_trimming": {"enabled": False, "keep_ratio": 0.75,
                                "min_experts_per_layer": 2},
        },
        "analysis": {"enabled": False},
        "validation": {
            "max_perplexity_increase": 100.0, "compare_original": True,
            "reject_invalid_models": True, "eval_samples": 2,
            "eval_sequence_length": 16, "speed_tokens": 3,
        },
        "output": {
            "save_factors": True, "save_report": True, "format": "safetensors",
            "dir": "results", "checkpoints_dir": "checkpoints",
            "logs_dir": "logs", "export_dense": False,
        },
    }
    from src.pipeline import AMCLPipeline
    pipe = AMCLPipeline(cfg, run_name="tiny-test", resume=False)
    payload = pipe.run(phase="all")

    assert len(payload["experiments"]) == 2
    for exp in payload["experiments"]:
        assert exp["checkpoint_dir"]
        ckpt = tmp_path / exp["checkpoint_dir"]
        assert (ckpt / "manifest.json").exists()
        assert (ckpt / "factors.safetensors").exists()
        assert (ckpt / "base.safetensors").exists()
    assert (tmp_path / "results" / "tiny-test" / "report.json").exists()
    assert (tmp_path / "results" / "tiny-test" / "report.csv").exists()
    assert (tmp_path / "results" / "tiny-test" / "report.md").exists()
    assert (tmp_path / "results" / "tiny-test" / "inspection.json").exists()
    assert (tmp_path / "results" / "tiny-test" / "sensitivity.json").exists()
    # pelo menos um experimento aprovado com limite permissivo
    assert len(payload["accepted"]) >= 1
    # checkpoint carregável
    best = payload["best"]
    loaded = load_factorized_checkpoint(best["checkpoint_dir"], dtype=torch.float32)
    ids = torch.randint(0, 256, (1, 8))
    with torch.no_grad():
        logits = loaded(input_ids=ids, use_cache=False).logits
    assert logits.shape == (1, 8, 256)
    assert torch.isfinite(logits).all()
