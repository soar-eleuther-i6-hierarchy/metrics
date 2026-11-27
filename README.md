# Does Structure Survive Scale? Diagnosing Hierarchy in Sparse Autoencoders

Companion code, synthetic benchmarks, calibration suites, and frozen evaluation artifacts for **"Does Structure Survive Scale? Diagnosing Hierarchy in SAEs"**.

Recent Sparse Autoencoder (SAE) variants — including **Matryoshka SAEs** and **Temporal SAEs (T-SAE)** — impose nested or temporal bottlenecks intended to organize features from coarse concepts to fine refinements. Because naive co-activation coverage $R = P(\text{parent} \mid \text{child})$ conflates genuine hierarchy with dense base-rate firing, token-frequency coincidences, feature splitting, and feature absorption, this repository provides a diagnostic metric suite and synthetic pathology benchmark to evaluate recovered feature graphs across three scales:

1. **Controlled synthetic benchmarks & trained toys** (`toygen/`, `synthdict/`, `scoring/`, `validation/`) — known ground-truth concept trees and confound worlds under controlled doses of absorption, splitting, and composition.
2. **PCFG transformers** (`outputs/pcfg-matryoshka/`) — Matryoshka SAEs trained on controlled probabilistic context-free grammar corpora across delimiter-density sweeps and layers.
3. **Pretrained LLMs** (`outputs/gemma-2-2b/`, `outputs/gemma-2-2b-tsae/`) — released Matryoshka SAEs (layers 1–24, $D = 32{,}768$ in 5 nested blocks) and Temporal SAEs (layer 12, $D = 16{,}384$ in 2 blocks) on `google/gemma-2-2b`.

---

## Repository Layout

| Path | Description |
| --- | --- |
| [`metrics/`](metrics/) | Core per-edge and neighbourhood metrics: reverse/forward coverage (`coverage.py`), PMI independence null (`independence_null.py`), rare-token survival (`token_control.py`), single-feature ablation gain (`reconstruction.py`), linear-probe $S_{\text{res}}$ rank check (`sres.py`), out-degree & superparent detection (`outdegree.py`), global & parent-conditioned sibling redundancy (`sibling_redundancy.py`), joint-child coverage & energy share (`joint_child.py`), within-block directed edges (`in_block.py`), and shared decision rules (`metrics/rules/`). |
| [`metrics_v2/`](metrics_v2/) | Grouped structure vs. pathology interface over the core metric functions, including feature-splitting detectors. |
| [`toygen/`](toygen/) | Synthetic concept-world generators (`hierarchy_overlap`, `hierarchy_orthogonal`, `dense`, `frequency`, `topical`). |
| [`synthdict/`](synthdict/) | Synthetic dictionary construction, non-negative least-squares (NNLS) activation fitting, and controlled injection of absorption, splitting, and composition. |
| [`scoring/`](scoring/) | Rule evaluation (`H_r`, `C_r`, `D_r`, `F_r`), Wilson confidence intervals, and SAEBench splitting/absorption baselines. |
| [`validation/`](validation/) | Three-tier calibration suite (`calibrate_on_synthetic_toy.py` — 17/17 scorecard rows covering all 21 metric functions; `calibrate_on_trained_toy.py` — trained Matryoshka SAE on the Bussmann tree; `qualitative_check.py` — Neuronpedia autointerp inspection; `threshold_sweep.py`). |
| [`reporting/`](reporting/) | Reproducible generators for paper tables and figures (`make_pure_metrics.py`, `make_survival_funnel.py`, `make_tsae_report.py`, `make_report_figures.py`, `make_report_tables.py`). |
| [`outputs/`](outputs/) | Frozen per-run reports (`metrics_report.json`, `second_pass.json`), calibration scorecards, threshold sweeps, and generated figures (`outputs/paper_figuers/`). |
| [`tests/`](tests/) | Unit tests, source-agnostic pipeline checks, rule verification, and closed-form mathematical checks. |
| [`PRECOMMIT.md`](PRECOMMIT.md) | Pre-committed metric definitions, rule thresholds, and synthetic benchmark specifications. |

---

## Installation

```bash
pip install -r requirements.txt
```

Run the offline unit and mathematical test suite (~4s, no GPU or network required):

```bash
pytest -q
```

---

## Reproducing Results

### 1. Offline calibrations & synthetic benchmarks (CPU)

```bash
# Tier-1 synthetic scorecard (17/17 checks across all 21 metric functions)
python3 validation/calibrate_on_synthetic_toy.py

# Regenerate pure-metrics tables, survival funnels, and paper figures from frozen reports
python3 -m reporting.make_pure_metrics
python3 -m reporting.make_survival_funnel
python3 -m reporting.make_tsae_report
python3 -m reporting.make_report_figures
python3 -m reporting.make_report_tables
```

### 2. Full LLM / SAE evaluation pipeline (`collect_statistics.py` → `run_metrics.py` → `run_token_metrics.py`)

Per-layer cached statistics (`exp0_stats.pt` and `token_cache/`, ~700 MB per layer) are excluded from Git by size. You can either recompute them on a GPU/MPS device or run the downstream stages from cached statistics:

```bash
# Inspect pipeline stages and satisfied inputs for the selected Gemma-2-2B layer
EXP0_LAYER=12 python3 run_pipeline.py --list

# Run the full pipeline on Gemma-2-2B layer 12 (include B3->B4 with EXP0_B3B4=1)
EXP0_LAYER=12 python3 run_pipeline.py

# Resume from stage 02 when exp0_stats.pt is already present
EXP0_LAYER=12 python3 run_pipeline.py --from 02
```

`collect_statistics.collect()` is source-agnostic: any model, corpus, and SAE exposing `.encode()`, `.decode()`, and `.W_dec` with a block-range configuration produces a schema-v2 `exp0_stats.pt` that `run_metrics.py` and `run_token_metrics.py` grade without modification.
