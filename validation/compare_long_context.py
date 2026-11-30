#!/usr/bin/env python3
"""Compare B0->B1 on gemma-2-2b layer 12: documents cut at 128 tokens (the paper) against
documents cut at 1,024 tokens (long_context_rerun.py).

Uses the repo's own funnel code (reporting.make_survival_funnel) on each statistics file
and its second_pass.json, so the numbers are computed exactly as in the paper.

    python3 -m validation.compare_long_context

Writes outputs/gemma-2-2b/layer_12/long_context_comparison.{json,md}.
`summarize` is shared with compare_flat_baseline.py and pcfg_matched_tsae.py.
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from reporting.make_survival_funnel import CHANCE_PMI, _frame, funnel_from_stats  # noqa: E402
from validation.extra_runs_paths import GEMMA_L12, RUNS_DIR, TSAE_L12  # noqa: E402

RUNS = {
    "Matryoshka, 128-token docs (paper)": GEMMA_L12,
    "Matryoshka, 1,024-token docs": RUNS_DIR / "long-context" / "gemma-2-2b" / "layer_12",
    "T-SAE, 128-token docs (paper)": TSAE_L12,
    "T-SAE, 1,024-token docs": RUNS_DIR / "long-context" / "gemma-2-2b-tsae" / "layer_12",
}


def summarize(d: Path) -> dict | None:
    if not (d / "exp0_stats.pt").exists() or not (d / "second_pass.json").exists():
        return None
    st = torch.load(d / "exp0_stats.pt", weights_only=False)
    pe = json.loads((d / "second_pass.json").read_text())["0->1"]["sres"]["edges"]
    fr = _frame(st)
    m1 = fr["m1"]
    total = fr["total"]
    pp = (fr["fire_p"] / total)[:, None].expand_as(m1)[m1]
    pmi = fr["pmi"][m1]
    fun = funnel_from_stats(st, pe)
    sres = [e["s_res"] for e in pe]
    out = {
        "tokens": total,
        "candidates": int(m1.sum()),
        "median_parent_rate": float(pp.median()),
        "median_pmi": float(pmi[~torch.isnan(pmi)].median()),
        "share_at_chance_pmi_below_0.5": float((pmi < CHANCE_PMI).double().mean()),
        "median_sres_probe_scored": statistics.median(sres) if sres else None,
        "n_probe_scored": len(sres),
        "funnel_counts_5_stages": fun["counts"],
        "valid_share": fun["counts"][-1] / max(1, fun["counts"][0]),
        "children_with_2plus_parents_among_candidates": float(((m1.sum(0) >= 2).sum() / max(1, (m1.sum(0) > 0).sum()))),
    }
    if fr["fire_p"].numel() == 128:                     # Matryoshka B0: the two hub latents
        fc_active = (fr["fire_c"] >= 20)
        for f in (44, 114):
            out[f"latent_{f}_firing_rate"] = float(fr["fire_p"][f] / total)
            out[f"latent_{f}_children_R_ge_0.5"] = int((fr["R"][f] >= 0.5)[fc_active].sum())
        out["active_B1_latents"] = int(fc_active.sum())
    return out


def main() -> None:
    res = {name: summarize(d) for name, d in RUNS.items()}
    (GEMMA_L12 / "long_context_comparison.json").write_text(json.dumps(res, indent=2))
    keys = ["tokens", "candidates", "median_parent_rate", "median_pmi", "share_at_chance_pmi_below_0.5",
            "median_sres_probe_scored", "funnel_counts_5_stages", "valid_share",
            "children_with_2plus_parents_among_candidates", "latent_44_firing_rate",
            "latent_114_firing_rate", "latent_44_children_R_ge_0.5", "latent_114_children_R_ge_0.5",
            "active_B1_latents"]
    names = [n for n in res if res[n]]
    lines = ["| quantity | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for k in keys:
        cells = []
        for n in names:
            v = res[n].get(k, "-")
            cells.append(f"{v:.3f}" if isinstance(v, float) else str(v))
        lines.append(f"| {k} | " + " | ".join(cells) + " |")
    (GEMMA_L12 / "long_context_comparison.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
