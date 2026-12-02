# Does Structure Survive Scale? Diagnosing Hierarchy in Sparse Autoencoders

Companion code, synthetic benchmarks, calibration suites, and frozen evaluation artifacts for **"Does Structure Survive Scale? Diagnosing Hierarchy in Sparse Autoencoders"**.

Hierarchical Sparse Autoencoder (SAE) variants — notably **Matryoshka SAEs** and **Temporal SAEs (T-SAEs)** — impose nested prefix or temporal-smoothness bottlenecks intended to organize latents from coarse concepts to fine refinements. Because raw co-activation coverage $R = P(\text{parent} \mid \text{child})$ conflates conceptual hierarchy with dense base-rate hubs, short-window positional features, token-frequency coincidences, feature splitting, and feature absorption, this repository provides a pre-committed diagnostic suite and synthetic pathology benchmark applied unchanged across four scales:

1. **Synthetic pathology benchmarks** (`toygen/`, `synthdict/`, `scoring/`) — known ground-truth hierarchies, dense worlds, token-frequency worlds, and document-topical worlds under controlled doses of absorption, splitting, and composition, scored with pre-committed rules (`H_r`, `C_r`, `D_r`, `F_r`).
2. **Trained 20-feature toy SAEs** (`outputs/toy_trained/`, `outputs/toy-temporal/`) — Matryoshka and Temporal SAEs trained on the standard Bussmann tree and a frequency-decorrelated control tree.
3. **PCFG transformers** (`outputs/pcfg-matryoshka/`) — 12 Matryoshka SAEs trained on 4-layer causal transformers across four formatting-delimiter densities $\times$ three base-model seeds.
4. **Pretrained LLM (`google/gemma-2-2b`)** (`outputs/gemma-2-2b/`, `outputs/gemma-2-2b-tsae/`) — released Matryoshka SAEs (layers 1–24, $D = 32{,}768$ in 5 nested blocks, including all 4 adjacent block pairs `B0->B1` to `B3->B4` and three inference sparsity regimes $L_0 \in \{90.6, 40.0, 20.0\}$) and Temporal SAEs (layer 12, $D = 16{,}384$ in 2 blocks, $L_0 = 20.0$).

---

## Repository Layout

| Path | Description |
| --- | --- |
| [`metrics/`](metrics/) | Core per-edge and neighbourhood metrics: reverse/forward coverage (`coverage.py`), PMI independence null (`independence_null.py`), rare-token survival (`token_control.py`), single-latent ablation gain (`reconstruction.py`), linear-probe $S_{\text{res}}$ alignment (`sres.py`), out-degree & dense-parent detection (`outdegree.py`), sibling redundancy (`sibling_redundancy.py`), joint-child coverage & energy share (`joint_child.py`), in-block containment (`in_block.py`), and pre-committed binary rules (`metrics/rules/`). |
| [`toygen/`](toygen/) | Synthetic concept-world generators (`hierarchy_overlap`, `hierarchy_orthogonal`, `dense`, `frequency`, `topical`). |
| [`synthdict/`](synthdict/) | Synthetic dictionary construction, non-negative least-squares (NNLS) activation fitting, and controlled injection of absorption, splitting, and composition. |
| [`scoring/`](scoring/) | Rule evaluation (`H_r`, `C_r`, `D_r`, `F_r`), Wilson 95% confidence intervals, and SAEBench baselines. |
| [`validation/`](validation/) | Calibration and robustness checks: `calibrate_on_synthetic_toy.py`, `calibrate_on_trained_toy.py`, `probe_trained_toys.py` (unit-norm vs. raw $S_{\text{res}}$ on the trained toys), `sparsity_sweep_gemma_l12.py` ($L_0 = 90.6 \to 40.0 \to 20.0$ across `B0->B1..B3->B4`), `check_jumprelu_threshold.py`, `flat_sae_baseline.py`, `long_context_rerun.py`, `pcfg_matched_tsae.py`, `check_superparents_domains_positions.py` (`#44` and `#114` across 11 domains and 1,024-token contexts) and `threshold_sweep.py`. See [`validation/README.md`](validation/README.md). |
| [`reporting/`](reporting/) | Generators for the paper figures: `make_survival_funnel.py`, `make_metric_ridges.py`, `make_icml_single_col_figures.py` (`pcfg_single_col.png` and `gemma_single_col.png`), `make_architecture_comparison.py`, `make_pcfg_confounds.py`, `make_sparsity_comparison.py`, `make_sres_figures.py`, `make_tsae_report.py` and `make_report_figures.py`, plus `make_pure_metrics.py`. |
| [`outputs/`](outputs/) | Frozen per-run JSON reports (`metrics_report.json`, `second_pass.json`, `sparsity_sweep_l0_91_40_20.json`, `superparents_44_114_domains_positions.json`, `sample_size_48k_vs_97k.json`, `threshold_sensitivity_l12.json`, `long_context_comparison.json`, `flat_baseline_comparison.json`, `jumprelu_threshold_check.json`, `pcfg-matryoshka/matched_tsae_comparison.json`, `toy-temporal/toy_probe/`), calibration suites, threshold sweeps, and generated figures (`outputs/paper_figuers/`). |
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

# Regenerate the paper figures. The .pt statistics files are gitignored and hosted on the Hub
# (see section 2); pass --stats-root if they live outside outputs/.
python3 -m reporting.make_survival_funnel \
    --toy outputs/toy-temporal/pipeline/matryoshka_toy \
    --tsae-toy outputs/toy-temporal/pipeline/tsaeip_s0 outputs/toy-temporal/pipeline/tsaeip_s1 outputs/toy-temporal/pipeline/tsaeip_s2 \
    --tsae-stats outputs/gemma-2-2b-tsae/layer_12/exp0_stats.pt
python3 -m reporting.make_metric_ridges
python3 -m reporting.make_icml_single_col_figures
python3 -m reporting.make_architecture_comparison
python3 -m reporting.make_pcfg_confounds
python3 -m reporting.make_sparsity_comparison
python3 -m reporting.make_sres_figures
python3 -m reporting.make_tsae_report
python3 -m reporting.make_report_figures
```

### 2. Full LLM / SAE evaluation & sparsity sweep (`collect_statistics.py` → `run_metrics.py` → `run_token_metrics.py`)

Per-layer statistics (`exp0_stats.pt`, ~400 MB per layer) and token caches are excluded from Git by size; all downstream JSON summaries are committed in `outputs/`. The statistics behind the committed gemma-2-2b reports are on the Hub under `paper/`:

```bash
# one layer, into the path the scripts expect (layers 01, 03, 06, 12, 18, 24)
hf download soar-eleuther-i6-hierarchy/experiment_0-stats paper/layer_12/exp0_stats.pt \
    --repo-type dataset --local-dir /tmp/exp0
mv /tmp/exp0/paper/layer_12/exp0_stats.pt outputs/gemma-2-2b/layer_12/
```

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
