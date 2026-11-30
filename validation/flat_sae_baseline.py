#!/usr/bin/env python3
"""Flat SAE baseline: blocks made by firing frequency alone.

Question: do nested (Matryoshka) or temporal (T-SAE) training give more valid parent-child
edges than simply putting the most frequent latents of a flat SAE first?

The flat SAE is Gemma Scope (gemma-2-2b, layer 12 residual stream, 16,384 latents, JumpReLU).
Its latents are sorted by firing rate, measured on pile-10k documents 400-799 so that the order
does not come from the graded tokens. The sorted dictionary is cut into blocks of the same sizes
as one of the two released SAEs:
  --split tsae        B0 = 3,276 most frequent latents, B1 = the next 13,108  (T-SAE sizes)
  --split matryoshka  B0 = 128, B1 = 384, B2 = the rest                      (Matryoshka B0, B1)
Edges are then graded on pile-10k documents 0-399 cut at 128 tokens, exactly as in the paper,
by the repo's own collect() and the same thresholds. The whole dictionary is kept, so the
reconstruction metric sees the full reconstruction.

The paper uses four runs (two sparsities x two splits):

    python3 -m validation.flat_sae_baseline --sae-id layer_12/width_16k/average_l0_22 --split tsae
    python3 -m validation.flat_sae_baseline --sae-id layer_12/width_16k/average_l0_22 --split matryoshka
    python3 -m validation.flat_sae_baseline --sae-id layer_12/width_16k/average_l0_82 --split tsae
    python3 -m validation.flat_sae_baseline --sae-id layer_12/width_16k/average_l0_82 --split matryoshka
    python3 -m validation.compare_flat_baseline

Each run writes <EXTRA_RUNS_DIR>/flat-baseline/flat-<l0>-<split>/layer_12/ (statistics, token
cache, w_dec.pt), then grades it with run_metrics.py and run_token_metrics.py (B0->B1 only).
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from validation.extra_runs_paths import METRICS, RUNS_DIR  # noqa: E402

OUT = RUNS_DIR / "flat-baseline"
os.environ.setdefault("TRANSFORMERLENS_ALLOW_MPS", "1")

SPLITS = {"tsae": [3276, 13108], "matryoshka": [128, 384, 16384 - 512]}


class PermutedSAE:
    """The flat SAE with its latents reordered by `perm` (most frequent first)."""

    def __init__(self, sae, perm: torch.Tensor):
        self.sae, self.perm = sae, perm
        self.inv = torch.argsort(perm)
        self.W_dec = sae.W_dec[perm]

    def encode(self, x):
        return self.sae.encode(x)[..., self.perm]

    def decode(self, f):
        return self.sae.decode(f[..., self.inv])


def tokens(model, start: int, n: int, ctx: int):
    from datasets import load_dataset
    ds = load_dataset("NeelNanda/pile-10k", split="train")
    texts = [t for t in ds["text"][start:start + n] if isinstance(t, str) and t.strip()]
    return [model.to_tokens(t, prepend_bos=True)[0][:ctx].cpu() for t in texts]


def collect_run(a, run_dir: Path) -> None:
    from sae_lens import SAE, HookedSAETransformer
    out = SAE.from_pretrained(release="gemma-scope-2b-pt-res", sae_id=a.sae_id, device=a.device)
    sae = (out[0] if isinstance(out, tuple) else out).eval()
    model = HookedSAETransformer.from_pretrained_no_processing("google/gemma-2-2b", device=a.device).eval()
    hook = "blocks.12.hook_resid_post"

    # 1. firing rates on held-out documents 400-799
    fire = torch.zeros(sae.W_dec.shape[0])
    n_tok = 0
    with torch.no_grad():
        for s in tokens(model, 400, 400, a.context):
            _, cache = model.run_with_cache(s[None].to(a.device), names_filter=hook)
            f = sae.encode(cache[hook][0, 1:].float())                # drop BOS, as the pipeline does
            fire += (f > 1e-3).sum(0).cpu()
            n_tok += f.shape[0]
    perm = torch.argsort(fire, descending=True)
    print(f"ordering pass: {n_tok} tokens; top-5 firing rates {[round(float(fire[i]) / n_tok, 3) for i in perm[:5]]}")

    # 2. statistics on documents 0-399 with the repo's collect()
    sizes = SPLITS[a.split]
    ranges, prev = [], 0
    for g in sizes:
        ranges.append((prev, prev + g))
        prev += g
    run_dir.mkdir(parents=True, exist_ok=True)
    wrapped = PermutedSAE(sae, perm.to(a.device))
    torch.save(wrapped.W_dec.detach().float().cpu(), run_dir / "w_dec.pt")
    cfg = SimpleNamespace(
        LAYER=12, HOOK_NAME=hook, SAE_ID=f"gemmascope_{a.sae_id}", SAE_RELEASE="gemma-scope-2b-pt-res",
        SAE_SOURCE=run_dir.parent.name, MATRYOSHKA_STEPS=[r[1] for r in ranges], BLOCK_RANGES=ranges,
        N_BLOCKS=len(ranges), D_SAE=prev, INCLUDE_B3_B4=True, FIRE_THRESHOLD=1e-3, BATCH_DOCS=8,
        CONTEXT_SIZE=a.context, SIBLING_BLOCKS=list(range(1, len(ranges))),
        IN_BLOCK_BLOCKS=list(range(len(ranges) - 1)), N_FREQ_BUCKETS=3, FREQ_HIGH_MASS=0.50,
        FREQ_MID_MASS=0.40, LOCAL_FREQ_BUCKETS=False, MIN_JOINT=30, CACHE_RESIDUALS=True,
        TOKEN_CACHE_DIR=run_dir / "token_cache", EXP0_STATS_PATH=run_dir / "exp0_stats.pt")
    os.chdir(METRICS)
    from collect_statistics import collect
    seqs = tokens(model, 0, a.docs, a.context)
    collect(model, wrapped, seqs, device=a.device, cfg=cfg, out_path=cfg.EXP0_STATS_PATH,
            extra_config={"source": "gemma-scope-flat", "sae_source": cfg.SAE_SOURCE, "n_docs": len(seqs),
                          "ordering": "firing rate on pile-10k docs 400-799", "split": a.split})
    print(f"wrote {cfg.EXP0_STATS_PATH}")


def grade_run(run_dir: Path, device: str) -> None:
    """Stages 02 and 03 on the run, B0->B1 only. run_token_metrics.py picks up w_dec.pt
    from the run directory."""
    env = os.environ | {"EXP0_OUT": str(OUT), "EXP0_RUN": f"{run_dir.parent.name}/layer_12",
                        "PYTHONPATH": str(METRICS)}
    subprocess.run([sys.executable, "run_metrics.py"], env=env, cwd=METRICS, check=True)
    subprocess.run([sys.executable, "run_token_metrics.py", "--pairs", "0->1", "--device", device],
                   env=env, cwd=METRICS, check=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sae-id", default="layer_12/width_16k/average_l0_22")
    ap.add_argument("--split", choices=SPLITS, default="tsae")
    ap.add_argument("--docs", type=int, default=400)
    ap.add_argument("--context", type=int, default=128)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--skip-collect", action="store_true", help="only grade an existing run")
    a = ap.parse_args()

    l0 = a.sae_id.rsplit("_", 1)[-1]
    run_dir = OUT / f"flat-l0{l0}-{a.split}" / "layer_12"
    if not a.skip_collect:
        collect_run(a, run_dir)
    grade_run(run_dir, a.device)


if __name__ == "__main__":
    main()
