# Does Structure Survive Scale? Diagnosing Hierarchy in Sparse Autoencoders

Companion code, synthetic benchmarks, calibration suites, and frozen evaluation artifacts for **"Does Structure Survive Scale? Diagnosing Hierarchy in Sparse Autoencoders"**.

Hierarchical Sparse Autoencoder (SAE) variants — notably **Matryoshka SAEs** and **Temporal SAEs (T-SAEs)** — impose nested prefix or temporal-smoothness bottlenecks intended to organize latents from coarse concepts to fine refinements. Because raw co-activation coverage $R = P(\text{parent} \mid \text{child})$ conflates genuine hierarchy with dense base-rate hubs, short-window positional features, token-frequency coincidences, feature splitting, and feature absorption, this repository provides a pre-committed diagnostic suite and synthetic pathology benchmark applied unchanged across four scales:

1. **Synthetic pathology benchmarks** (`toygen/`, `synthdict/`, `scoring/`) — known ground-truth hierarchies, dense worlds, and token-frequency worlds under controlled doses of absorption and splitting, scored with pre-committed rules (`H_r`, `C_r`, `D_r`, `F_r`).
2. **Trained 20-feature toy SAEs** (`outputs/toy_trained/`, `outputs/toy-temporal/`) — Matryoshka and Temporal SAEs trained on the standard Bussmann tree and a frequency-decorrelated control tree.
3. **PCFG transformers** (`outputs/pcfg-matryoshka/`) — 12 Matryoshka SAEs trained on 4-layer causal transformers across four formatting-delimiter densities $\times$ three base-model seeds.
4. **Pretrained LLM (`google/gemma-2-2b`)** (`outputs/gemma-2-2b/`, `outputs/gemma-2-2b-tsae/`) — released Matryoshka SAEs (layers 1–24, $D = 32{,}768$ in 5 nested blocks, including all 4 adjacent block pairs `B0->B1` to `B3->B4` and three inference sparsity regimes $L_0 \in \{90.6, 40.0, 20.0\}$) and Temporal SAEs (layer 12, $D = 16{,}384$ in 2 blocks, $L_0 = 20.0$).

---

## Repository Layout

| Path | Description |
| --- | --- |
| [`metrics/`](metrics/) | Core per-edge and neighbourhood metrics: reverse/forward coverage (`coverage.py`), PMI independence null (`independence_null.py`), rare-token survival (`token_control.py`), single-latent ablation gain (`reconstruction.py`), linear-probe $S_{\text{res}}$ alignment (`sres.py`), out-degree & dense-parent detection (`outdegree.py`), sibling redundancy (`sibling_redundancy.py`), joint-child coverage & energy share (`joint_child.py`), in-block containment (`in_block.py`), and pre-committed binary rules (`metrics/rules/`). |
| [`metrics_v2/`](metrics_v2/) | Grouped structure vs. pathology interface over the core metric functions, including feature-splitting detectors. |
| [`toygen/`](toygen/) | Synthetic concept-world generators (`hierarchy_overlap`, `hierarchy_orthogonal`, `dense`, `frequency`, `topical`). |
| [`synthdict/`](synthdict/) | Synthetic dictionary construction, non-negative least-squares (NNLS) activation fitting, and controlled injection of absorption, splitting, and composition. |
| [`scoring/`](scoring/) | Rule evaluation (`H_r`, `C_r`, `D_r`, `F_r`), Wilson 95% confidence intervals, and SAEBench baselines. |
| [`validation/`](validation/) | Calibration and audit scripts: `calibrate_on_synthetic_toy.py` (synthetic pathology calibration), `calibrate_on_trained_toy.py`, `probe_trained_toys.py` (unit-norm vs. raw $S_{\text{res}}$ on trained 20-feature toys), `sparsity_sweep_gemma_l12.py` ($L_0 = 90.6 \to 40.0 \to 20.0$ sweep across `B0->B1..B3->B4`), `check_superparents_domains_positions.py` (`#44` and `#114` across 11 domains and 1,024-token contexts), `qualitative_check.py`, and `threshold_sweep.py`. |
| [`reporting/`](reporting/) | Reproducible generators for paper tables and figures (`make_pure_metrics.py`, `make_survival_funnel.py`, `make_tsae_report.py`, `make_report_figures.py`, `make_report_tables.py`). |
| [`outputs/`](outputs/) | Frozen per-run JSON reports (`metrics_report.json`, `second_pass.json`, `sparsity_sweep_l0_91_40_20.json`, `superparents_44_114_domains_positions.json`, `sample_size_48k_vs_97k.json`, `threshold_sensitivity_l12.json`, `toy-temporal/toy_probe/`), calibration suites, threshold sweeps, and generated figures (`outputs/paper_figuers/`). |
| [`tests/`](tests/) | Offline unit tests, source-agnostic pipeline checks, rule verification, and closed-form mathematical checks. |
| [`PRECOMMIT.md`](PRECOMMIT.md) | Pre-committed metric definitions, rule thresholds, and synthetic benchmark specifications. |

---

## Installation & Verification

```bash
pip install -r requirements.txt
pytest -q
```

---

## Reproducing Paper Tables & Figures

### 1. Offline calibrations & committed report figures (CPU, no GPU required)

```bash
# Run the synthetic pathology calibration suite
python3 validation/calibrate_on_synthetic_toy.py

# Regenerate survival funnels, pure-metrics tables, and report figures from committed JSONs
python3 -m reporting.make_pure_metrics
python3 -m reporting.make_survival_funnel
python3 -m reporting.make_tsae_report
python3 -m reporting.make_report_figures
python3 -m reporting.make_report_tables
```

### 2. Full LLM / SAE evaluation & sparsity sweep (`collect_statistics.py` → `run_metrics.py` → `run_token_metrics.py`)

Per-layer cached activation tensors (`exp0_stats.pt` and `token_cache/`, ~700 MB per layer) are excluded from Git by size; all downstream JSON summaries are committed in `outputs/`.

```bash
# Run the full pipeline on Gemma-2-2B layer 12 (set EXP0_B3B4=1 to include B3->B4)
EXP0_LAYER=12 python3 run_pipeline.py

# Run the three-regime L0 = 90.6 -> 40.0 -> 20.0 sparsity sweep on cached Layer-12 residuals
python3 validation/sparsity_sweep_gemma_l12.py \
    --stats outputs/gemma-2-2b/layer_12/exp0_stats.pt \
    --shard outputs/gemma-2-2b/layer_12/token_cache/shard_0000.pt \
    --sae-weights /path/to/sae_weights.safetensors
```

---

## License

Released under the [MIT License](LICENSE).
