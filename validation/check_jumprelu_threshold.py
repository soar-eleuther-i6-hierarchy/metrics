#!/usr/bin/env python3
"""Is the exported JumpReLU threshold of the gemma-2-2b Matryoshka SAE wrong, or is our
activation pipeline different from the one it was trained on?

The checkpoint's cfg.json says it was trained on chanind/pile-uncopyrighted-gemma-1024-abbrv-1B
(pre-tokenized, 1,024-token contexts, BOS prepended), at blocks.12.hook_resid_post, with
normalize_activations = none and BatchTopK k = 40. So we read sequences from that exact dataset,
run them through the model the way SAELens loads it, and measure L0 three ways:
  - with the exported threshold (what SAE.encode does),
  - with the threshold that gives exactly k = 40 on these tokens,
  - and the share of the 40 training latents per token that the exported threshold keeps.
If L0 is about 90 here too, the mismatch is in the export, not in our data or preprocessing.

    python3 -m validation.check_jumprelu_threshold --seqs 24

Writes outputs/gemma-2-2b/layer_12/jumprelu_threshold_check.json.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from validation.extra_runs_paths import GEMMA_L12  # noqa: E402

os.environ.setdefault("TRANSFORMERLENS_ALLOW_MPS", "1")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqs", type=int, default=24, help="1,024-token training sequences to read")
    ap.add_argument("--device", default="mps")
    args = ap.parse_args()

    from datasets import load_dataset
    from sae_lens import SAE, HookedSAETransformer

    out = SAE.from_pretrained(release="gemma-2-2b-res-matryoshka-dc", sae_id="blocks.12.hook_resid_post",
                              device=args.device)
    sae = (out[0] if isinstance(out, tuple) else out).eval()
    cfg = sae.cfg.to_dict() if hasattr(sae.cfg, "to_dict") else dict(vars(sae.cfg))
    thr = sae.threshold.detach().float().cpu()
    print("architecture", cfg.get("architecture"), "| threshold min/max", float(thr.min()), float(thr.max()))

    model = HookedSAETransformer.from_pretrained_no_processing(
        "google/gemma-2-2b", device=args.device, center_writing_weights=False).eval()

    ds = load_dataset("chanind/pile-uncopyrighted-gemma-1024-abbrv-1B", split="train", streaming=True)
    col = None
    seqs = []
    for row in ds:
        col = col or next(k for k in row if k in ("input_ids", "tokens", "token_ids"))
        seqs.append(torch.tensor(row[col][:1024]))
        if len(seqs) >= args.seqs:
            break
    print(f"{len(seqs)} sequences of {len(seqs[0])} tokens from the training dataset (column {col!r})")

    pre_all = []
    with torch.no_grad():
        for s in seqs:
            _, cache = model.run_with_cache(s[None].to(args.device), names_filter=sae.cfg.hook_name
                                            if hasattr(sae.cfg, "hook_name") else "blocks.12.hook_resid_post")
            x = list(cache.values())[0][0].float()
            x_in = x - sae.b_dec if cfg.get("apply_b_dec_to_input", True) else x
            pre = torch.relu(x_in @ sae.W_enc + sae.b_enc)             # pre-activations, [T, D]
            pre_all.append(pre.cpu())
    pre = torch.cat(pre_all)                                            # [N, D]
    bos = torch.zeros(len(pre), dtype=torch.bool)
    off = 0
    for s in seqs:
        bos[off] = True
        off += len(s)

    def l0(threshold, mask):
        return float((pre[mask] > threshold).sum(1).float().mean())

    keep = ~bos
    exported = float(thr.median())
    flat = pre[keep].flatten()
    k40 = float(torch.topk(flat, 40 * int(keep.sum())).values.min())   # global BatchTopK threshold
    k20 = float(torch.topk(flat, 20 * int(keep.sum())).values.min())
    res = {
        "dataset": "chanind/pile-uncopyrighted-gemma-1024-abbrv-1B (the checkpoint's training data)",
        "sequences": len(seqs), "tokens_without_bos": int(keep.sum()),
        "hook": "blocks.12.hook_resid_post", "normalize_activations": cfg.get("normalize_activations"),
        "apply_b_dec_to_input": cfg.get("apply_b_dec_to_input"),
        "exported_threshold": exported,
        "L0_exported_threshold_no_bos": l0(thr, keep),
        "L0_exported_threshold_all_positions": l0(thr, torch.ones_like(keep)),
        "threshold_for_k40_on_training_data": k40,
        "threshold_for_k20_on_training_data": k20,
        "L0_at_k40_threshold_no_bos": l0(k40, keep),
    }
    (GEMMA_L12 / "jumprelu_threshold_check.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
