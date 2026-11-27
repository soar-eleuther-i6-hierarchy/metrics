"""Cross-domain (11 categories) and long-context positional (1,024 tokens) evaluation
of Gemma-2-2B Layer-12 Matryoshka B0 superparents #44 and #114 (Figure 2c, Appendix Table 20).

Usage:
    python3 validation/check_superparents_domains_positions.py \
        --texts texts.json \
        --device cuda \
        --out outputs/gemma-2-2b/layer_12/superparents_44_114_domains_positions.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config as C  # noqa: E402
from utils import sae_utils as U  # noqa: E402

FEATS = [44, 114]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--texts", type=Path, required=True, help="JSON mapping category name -> list of documents")
    ap.add_argument("--device", type=str, default="cuda", help="cuda / mps / cpu")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs/gemma-2-2b/layer_12/superparents_44_114_domains_positions.json")
    args = ap.parse_args()

    model = U.load_model(args.device)
    sae = U.load_sae(args.device)
    texts = json.loads(args.texts.read_text())

    @torch.no_grad()
    def acts(text: str, ctx: int) -> torch.Tensor:
        toks = model.to_tokens(text, prepend_bos=C.PREPEND_BOS)[:, :ctx]
        _, cache = model.run_with_cache(toks, stop_at_layer=C.LAYER + 1, names_filter=C.HOOK_NAME)
        return sae.encode(cache[C.HOOK_NAME][0, 1:])  # exclude BOS at position 0

    res = {}
    for cat, docs in texts.items():
        if cat.startswith("_"):
            continue
        n = 0
        fire = torch.zeros(len(FEATS), device=args.device)
        amp = torch.zeros(len(FEATS), device=args.device)
        l0 = 0.0
        for d in docs:
            a = acts(d, C.CONTEXT_SIZE)
            f = a[:, FEATS] > C.FIRE_THRESHOLD
            n += a.shape[0]
            fire += f.sum(0)
            amp += (a[:, FEATS] * f).sum(0)
            l0 += float((a > C.FIRE_THRESHOLD).sum())
        res[cat] = {
            "tokens": n,
            "L0": l0 / max(n, 1),
            **{f"rate_{k}": float(fire[i] / max(n, 1)) for i, k in enumerate(FEATS)},
            **{f"mean_act_{k}": float(amp[i] / max(float(fire[i]), 1.0)) for i, k in enumerate(FEATS)},
        }

    long_key = "_long English (Pile, >= 1024 tokens)"
    if long_key in texts:
        bins = [(1, 128), (128, 512), (512, 1024)]
        acc = {b: [0, 0.0, 0, 0] for b in bins}
        for d in texts[long_key]:
            a = acts(d, 1024)
            fired = a > C.FIRE_THRESHOLD
            for lo, hi in bins:
                s = fired[lo - 1 : hi - 1]
                if s.shape[0]:
                    acc[(lo, hi)][0] += s.shape[0]
                    acc[(lo, hi)][1] += float(s.sum())
                    acc[(lo, hi)][2] += int(s[:, 44].sum())
                    acc[(lo, hi)][3] += int(s[:, 114].sum())
        res["_L0_by_position_long_docs"] = {
            f"{lo}-{hi - 1}": {
                "tokens": v[0],
                "L0": v[1] / max(v[0], 1),
                "rate_44": v[2] / max(v[0], 1),
                "rate_114": v[3] / max(v[0], 1),
            }
            for (lo, hi), v in acc.items()
        }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2))
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
