#!/usr/bin/env python3
"""Rebuild the gemma-2-2b layer-12 edges on long documents.

The paper's edges come from 400 pile-10k documents cut at 128 tokens, which makes the
document-start latent #114 look dense. This reruns the repo's own pipeline, unchanged, with
documents cut at 1,024 tokens instead, and with about the same number of tokens as the paper's
97K-token check (96,755 non-BOS tokens), so that only the context length changes.

    python3 -m validation.long_context_rerun matryoshka   # stage 01 for the released Matryoshka SAE
    python3 -m validation.long_context_rerun tsae         # stage 01 for the released T-SAE
    python3 -m validation.long_context_rerun grade        # stages 02 and 03 for both, B0->B1 only
    python3 -m validation.compare_long_context            # the summary table

Everything is written under <EXTRA_RUNS_DIR>/long-context/. The T-SAE step calls
adapters/from_tsae_gemma.py in the parent repository and needs the T-SAE checkpoint
(TSAE_CKPT, default <parent repo>/data/temporal-saes-gemma-l12).
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from validation.extra_runs_paths import METRICS, PARENT_REPO, RUNS_DIR, TSAE_CKPT  # noqa: E402

OUT = RUNS_DIR / "long-context"
CONTEXT = 1024
TARGET_TOKENS = 96_755          # the paper's 97K-token check, so only context length changes
DEVICE = os.environ.get("DEVICE", "mps")
ENV = os.environ | {"EXP0_OUT": str(OUT), "EXP0_LAYER": "12", "TRANSFORMERLENS_ALLOW_MPS": "1",
                    "PYTHONPATH": str(METRICS)}


def n_docs_for_target() -> int:
    """First N pile-10k documents whose non-BOS tokens, cut at CONTEXT, reach TARGET_TOKENS."""
    from datasets import load_dataset
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("google/gemma-2-2b")
    ds = load_dataset("NeelNanda/pile-10k", split="train")
    total = 0
    for i, t in enumerate(ds["text"]):
        if not (isinstance(t, str) and t.strip()):
            continue
        total += min(len(tok(t)["input_ids"]), CONTEXT) - 1          # input_ids include BOS
        if total >= TARGET_TOKENS:
            return i + 1
    raise SystemExit("pile-10k too small")


def matryoshka(n_docs: int) -> None:
    os.environ.update(ENV)
    os.chdir(METRICS)
    import config as C
    C.CONTEXT_SIZE = CONTEXT
    C.archive_run_dir = lambda stamp: None        # keep the extra run out of the archive
    import collect_statistics
    sys.argv = ["collect_statistics.py", "--docs", str(n_docs), "--device", DEVICE]
    collect_statistics.main()


def tsae(n_docs: int) -> None:
    out_dir = OUT / "gemma-2-2b-tsae" / "layer_12"
    out_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, str(PARENT_REPO / "adapters" / "from_tsae_gemma.py"), "--ckpt", str(TSAE_CKPT),
                    "--out-dir", str(out_dir), "--docs", str(n_docs), "--context", str(CONTEXT),
                    "--device", DEVICE], env=ENV | {"EXP0_METRICS": str(METRICS)}, cwd=METRICS, check=True)


def grade() -> None:
    runs = [("gemma-2-2b/layer_12", []),
            ("gemma-2-2b-tsae/layer_12", ["--w-dec", str(TSAE_CKPT / "ae.pt")])]
    for run, extra in runs:
        env = ENV | {"EXP0_RUN": run}
        subprocess.run([sys.executable, "run_metrics.py"], env=env, cwd=METRICS, check=True)
        subprocess.run([sys.executable, "run_token_metrics.py", "--pairs", "0->1", "--device", DEVICE, *extra],
                       env=env, cwd=METRICS, check=True)


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    if what in ("matryoshka", "tsae"):
        n = n_docs_for_target()
        print(f"{n} documents at context {CONTEXT} give about {TARGET_TOKENS:,} non-BOS tokens")
        (matryoshka if what == "matryoshka" else tsae)(n)
    elif what == "grade":
        grade()
    else:
        raise SystemExit(__doc__)
