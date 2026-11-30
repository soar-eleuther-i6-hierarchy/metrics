"""Shared paths for the extra gemma and PCFG runs behind the paper's robustness checks.

The checks are: a flat SAE baseline (flat_sae_baseline.py), the same edges on long
documents (long_context_rerun.py), Matryoshka against T-SAE with matched blocks on PCFG
(pcfg_matched_tsae.py), and the exported JumpReLU threshold (check_jumprelu_threshold.py).

Their intermediate runs (statistics, token caches, per-run reports) go under
EXTRA_RUNS_DIR, by default outputs/extra_runs/, which git ignores. Only the summary
files they print are kept in the repo, next to the paper's own runs.

Two of the checks call adapters/ from the parent repository (soar-eleuther-i6-hierarchy),
which holds this repo as its `metrics/` folder.
"""
from __future__ import annotations

import os
from pathlib import Path

METRICS = Path(__file__).resolve().parents[1]
PARENT_REPO = METRICS.parent          # holds adapters/ and data/
PAPER_OUT = METRICS / "outputs"       # the paper's runs
RUNS_DIR = Path(os.environ.get("EXTRA_RUNS_DIR", PAPER_OUT / "extra_runs"))
GEMMA_L12 = PAPER_OUT / "gemma-2-2b" / "layer_12"
TSAE_L12 = PAPER_OUT / "gemma-2-2b-tsae" / "layer_12"
TSAE_CKPT = Path(os.environ.get("TSAE_CKPT", PARENT_REPO / "data" / "temporal-saes-gemma-l12"))
