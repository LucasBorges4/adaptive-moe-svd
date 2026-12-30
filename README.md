# Adaptive MoE-SVD Lab (AMCL)

Pipeline de compressão pós-treinamento para modelos MoE, **CPU-first**, com
seleção adaptativa de ranks, SVD ponderada por ativações, compartilhamento de
matrizes V, checkpoint Hugging Face fatorizado e quality gate automático.

> **Estado:** código escrito e revisado por inspeção estática, **ainda não
> executado** (por instrução explícita). A primeira execução recomendada é
> `pytest -q` em um modelo MoE minúsculo, depois o pipeline no OLMoE.

---

## 1. Fluxo

```
Modelo HF (safetensors)
   │
   ├─ Fase 1  Discovery    src/discovery/model_inspector.py, memory_estimator.py
   ├─ Fase 2  Calibration  src/calibration/*  (dataset_loader, hooks, router stats)
   ├─ Fase 3a Analysis     src/analysis/*     (weight scanner, redundância, Fisher, ablation)
   ├─ Fase 3b MoE-SVD      src/compression/*  (sensitivity, activation_svd,
   │                                           rank_selector, matrix_sharing, expert_trimming)
   ├─ Fase 4  Validation   src/evaluation/*   (perplexidade, velocidade, quality gate, relatórios)
   └─ Output               checkpoint fatorizado + report.{json,csv,md} + config de execução
```

Orquestração: `src/pipeline.py` (CLI `python -m src.pipeline`).

---

## 2. Estrutura

```
adaptive-moe-svd/  (este repositório)
├── configs/default.yaml
├── src/
│   ├── discovery/      model_inspector.py, memory_estimator.py
│   ├── calibration/    dataset_loader.py, activation_collector.py, expert_router_stats.py
│   ├── analysis/       weight_scanner.py, redundancy_detector.py, importance_estimator.py
│   ├── compression/    sensitivity.py, activation_svd.py, rank_selector.py,
│   │                   matrix_sharing.py, expert_trimming.py
│   ├── export/         factorized_checkpoint.py, hf_export.py
│   ├── evaluation/     perplexity.py, quality_tests.py, speed_benchmark.py, comparison.py
│   └── pipeline.py
├── scripts/            install.sh, run.sh, resume.sh
├── tests/              test_core.py
├── checkpoints/  results/  logs/   (criados em tempo de execução)
├── requirements.txt  pyproject.toml  README.md
```

---

## 3. Decisões de implementação (importantes)

### 3.1 Sensibilidade
`S_L = Σ_i f_i · p_i · a_i`

- `f_i`: frequência de seleção do expert (estatísticas do router).
- `p_i`: *stable rank* normalizado do espectro de pesos (`(Σs²)² / Σs⁴ / min(out,in)`).
- `a_i`: fração de ativações além de `outlier_sigma` (default 6) vezes o RMS.

Para modelos grandes, `sensitivity_max_experts_per_layer` limita o SVD de
sensibilidade a uma amostra determinística por camada (os demais usam a média).
`layer_weights` normalizados (média 1) alimentam a alocação de ranks.

### 3.2 Covariância das ativações (RAM vs exatidão)
- `dim <= covariance_full_dim_limit` (default 1024): covariância completa
  `C = XᵀX/n + λI` em float64 e Cholesky exato.
- `dim > limite` (ex.: hidden 2048 do OLMoE): aproximação **diagonal**
  `C ≈ diag(mean(x²)) + λI` (estilo ASVD). Memória O(dim) por matriz, em vez
  de O(dim²) — sem isso, 16 camadas × 64 experts × 2 projeções × 16 MB
  estourariam os 25 GB. Atenção: no OLMoE o `down_proj` tem entrada 1024;
  com o limite default 1024 ele ainda usaria covariância completa (~8,6 GB).
  O `configs/kaggle.yaml` usa `covariance_full_dim_limit: 512` para manter
  tudo diagonal no Kaggle (~30 GB de RAM).

### 3.2.1 Nome do dataset
O `huggingface_hub` atual exige `namespace/nome`; `wikitext` foi alterado para
`Salesforce/wikitext` nos configs. `dataset_loader.resolve_dataset_id` também
traduz aliases legados (`wikitext`, `c4`, `pile`, `ptb-text-only`).

### 3.3 MoE-SVD
`W_aw = W L`, `W_aw = U Σ Vᵀ`, `W' = U_r Σ_r V_rᵀ L⁻¹ = A_r B_r`.
Reconstrução é feita por multiplicação fatorizada (`x @ Bᵀ @ Aᵀ`), nunca
materializando `W'` no checkpoint. Inclui regularização/jitter e fallback
por autodecomposição quando o Cholesky falha.

### 3.4 Escolha de rank (orçamento de parâmetros)
Custo fatorizado por matriz: `r · (out + in · share_factor)`, com
`share_factor = top_k_u / E` quando V é compartilhada. Rank proposto
`r_m(α) = clip(round(α · min(out,in,max_rank) · w_layer), min_rank, max_rank)`;
busca binária em `α` para atingir `1 - target_reduction` dos parâmetros dos
experts. Matrizes cujo rank atinge o máximo são mantidas intactas
(`selective_decomposition`).

### 3.4.1 Orçamento de ranks com compartilhamento (atenção ao `max_rank`)
Com `share_v_matrix: true` e `top_k_u: 2` em um MoE de 64 experts (OLMoE), o
custo de B fica diluído e `max_rank: 512` já implica **redução mínima de ~66%**
— as metas 20/30/40/50% colapsariam para o mesmo plano (o pipeline agora
emite um aviso de *overshoot*). O default foi ajustado para `max_rank: 1536`,
faixa que permite experimentos graduais de 20% a 60% no OLMoE. Para metas
muito leves, desligue `share_v_matrix` ou aumente `top_k_u`.

`selective_decomposition` só mantém uma matriz intacta quando o rank escolhido
atinge o posto completo real (`min(out, in)`), e não o `max_rank`.

### 3.5 Compartilhamento de V / `top_k_u`
Interpretação adotada (documentada, já que o pseudocódigo do artigo é
simplificado): `top_k_u` é o número de **clusters de B** por projeção/camada.
Os `top_k_u` experts mais importantes (sensibilidade/frequência) são âncoras;
cada outro expert é atribuído ao âncora com subespaço de linhas de B mais
similar (ângulos principais) e seu `A` é **re-ajustado** por mínimos quadrados
para o B compartilhado: `A_i = W_i Bᵀ (B Bᵀ + εI)⁻¹`. O B é gravado uma única
vez (`factors.safetensors`) e referenciado pelos demais experts.

### 3.6 Trimming de experts (REAP-like, desligado por padrão)
`score_i = peso_médio_do_gate_i · Π ‖W_i‖_F`, mantendo `keep_ratio` experts
(≥ `min_experts_per_layer`). Suporta layout fundido OLMoE (fatia parâmetro 3D
e router) e ModuleList (Mixtral-like). Após o trimming, ativações e estatísticas
do router são remapeadas para os novos índices e `top_k` é limitado a `E`.

### 3.7 Checkpoint fatorizado (`amcl-factorized-v1`)
```
checkpoint/
  config.json
  base.safetensors      # tudo exceto as matrizes dos experts
  factors.safetensors   # A por expert, B deduplicado por cluster, densos mantidos
  manifest.json         # expert -> fatores, ranks, contagens de parâmetros
  tokenizer files
```
`load_factorized_checkpoint()` instancia o modelo via `AutoConfig` +
`AutoModelForCausalLM.from_config`, carrega a base e substitui os experts:
- **OLMoE fundido**: `FactorizedOlmoeExperts` executa `gate_up_proj`/`down_proj`
  fatorizados sem reconstruir W.
- **ModuleList (Mixtral/Qwen-like)**: troca cada Linear por `LowRankLinear`.
- `hf_export.materialize_factorized_model()` reconstrói o modelo denso
  (`W' = A @ B`) para compatibilidade com llama.cpp/GGUF — perdendo a economia
  de armazenamento, como esperado.

### 3.8 Quality gate
`decide_acceptance`: rejeita se a meta de redução não for atingida ou se
`(PPL_comprimida - PPL_original) / PPL_original > max_perplexity_increase`
(default 10%). Perplexidade e velocidade são medidas em amostras de avaliação
separadas (offset após as amostras de calibração).

### 3.9 Retomada
- `checkpoints/<run>/calibration_stats.pt`
- `checkpoints/<run>/target_XX/layer_XXX.pt` (por camada)
- `checkpoints/<run>/target_XX/plan.json`
- `results/<run>/baseline.json`
Com `--resume` (ou `scripts/resume.sh`), calibração, camadas e baseline já
existentes são reaproveitados; checkpoint final existente pula a compressão.

---

## 4. Instalação (Manjaro)

```bash
bash scripts/install.sh          # cria .venv e instala requirements.txt
source .venv/bin/activate
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6
export TOKENIZERS_PARALLELISM=false
```

`datasets` é necessário para wikitext; sem ele, use `local_text_path` em
`configs/default.yaml` (arquivo `.txt` ou `.jsonl`).

## 5. Uso

```bash
# 1) Testes em modelos MoE minúsculos (rápido, CPU)
pytest -q

# 2) Inspeção de arquitetura (não comprime)
python -m src.pipeline --config configs/default.yaml --phase inspect

# 3) Calibração + sensibilidade
python -m src.pipeline --config configs/default.yaml --phase calibrate

# 4) Análise de redundância/importância (weight scan, Fisher, ablation)
python -m src.pipeline --config configs/default.yaml --phase analyze \
  --run-name olmoe_lab

# 5) Pipeline completo (metas padrão 20/30/40/50/60%)
python -m src.pipeline --config configs/default.yaml \
  --run-name olmoe_lab --targets 20,30

# 6) Retomar após interrupção
python -m src.pipeline --config configs/default.yaml --resume --run-name olmoe_lab
# ou: bash scripts/resume.sh --run-name olmoe_lab
```

Saídas em `results/<run>/`:
`report.json`, `report.csv`, `report.md`, `inspection.json`,
`calibration_report.json`, `sensitivity.json`, `analysis.json` (se habilitado),
`baseline.json` e `target_XX/checkpoint/` + `target_XX/report.json`.

---

## 5.1 Kaggle (importar e executar)

O repositório pode ser clonado ou instalado diretamente no notebook Kaggle.
Ative **Internet** em *Settings* (necessário para baixar o modelo/dataset).

```bash
# Célula 1 — obter o código
!git clone https://github.com/LucasBorges4/adaptive-moe-svd.git
%cd adaptive-moe-svd
!pip install -q -e .

# Célula 2 — ambiente CPU
import os
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# Célula 3 — inspeção e teste primeiro (rápido)
!amcl --config configs/kaggle.yaml --phase inspect
!pytest -q

# Célula 4 — compressão (comece com 20% e 32 amostras)
!amcl --config configs/kaggle.yaml --run-name olmoe_kaggle --targets 20

# Célula 5 — ver relatório e baixar resultados
!cat results/olmoe_kaggle/report.md
```

Alternativa sem clonar (instala o pacote no ambiente do Kaggle):

```bash
!pip install -q "git+https://github.com/LucasBorges4/adaptive-moe-svd.git"
```

No Kaggle, a GPU opcional (T4) ainda não é usada pelo pipeline (CPU-first);
para usá-la futuramente basta mudar `hardware.device` para `"cuda"` e
`model.dtype` para `"float16"` — os módulos de SVD/calibração já usam
`device`/`dtype` da config.

## 6. Limitações conhecidas

1. **llama.cpp/GGUF**: o checkpoint fatorizado exige runtime que leia
   `manifest.json` e execute os fatores (este repositório fornece o loader
   PyTorch). Para converter para GGUF, use `materialize_factorized_model` e
   aceite o tamanho denso.
2. **Arquiteturas**: suporte para experts fundidos `gate_up_proj` + `down_proj`
   (OLMoE e Mixtral no transformers 5.x) e para ModuleList estilo Mixtral/Qwen
   em versões antigas; outros layouts levantam `NotImplementedError` explícito.
   A SVD usa `torch.svd_lowrank` automaticamente quando o rank é pequeno em
   relação a `min(out, in)`; ranks altos usam SVD completa (LAPACK, mais lenta
   em CPU — no Kaggle, comece com uma meta (20%) ou poucas camadas).
3. **Escala**: o modelo original precisa caber na RAM durante a compressão
   (OLMoE 1B-7B em fp16 ≈ 14 GB + buffers; estimador avisa se exceder
   `max_ram_gb`). Carregamento camada-a-camada a partir de safetensors e
   offloading não estão implementados nesta versão.
4. **`trim_u_matrices`** está no YAML por compatibilidade com a especificação,
   mas a semântica conservadora atual usa `top_k_u` como clusters de B; não há
   descarte de fatores U.
5. **`lm-evaluation-harness`** é integração opcional (`run_lm_eval`), acionada
   apenas se o pacote `lm_eval` estiver instalado.
6. **Qualidade do código/testes**: nada foi executado ainda; espere ajustes
   finos de API (ex.: assinatura de `from_config`, particularidades de
   `OlmoeConfig`) na primeira rodada de testes.

## 7. Roadmap sugerido

1. Rodar `pytest -q`; depois `--phase inspect` e `--phase calibrate` em um
   modelo MoE pequeno; conferir `calibration_report.json` e `sensitivity.json`.
2. Reproduzir 20% no OLMoE com `--targets 20` e validar o checkpoint fatorizado.
3. Integrar ideias do D²-MoE (base + deltas, Fisher) e REAP (importância por
   saída do expert) no `importance_estimator.py` e `expert_trimming.py`.
4. Adicionar suporte a carregamento streaming camada-a-camada e export GGUF
   via runtime próprio compatível com fatores compartilhados.
