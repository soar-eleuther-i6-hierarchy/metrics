"""
Matryoshka gemma-2-2b L12 at three inference thresholds, on all four adjacent block pairs:
the exported JumpReLU threshold (L0 = 90.6), the threshold calibrated to the training target
k = 40 (L0 = 40.0), and the one matched to the T-SAE's sparsity (L0 = 20.0).

    python3 -m reporting.make_sparsity_comparison [--stats-root DIR] [--out DIR]

Output: matryoshka_L0_91_vs_40.png under outputs/paper_figuers/ (or --out).

Panels: (a) share of candidate edges with a negative parent or child ablation gain,
(b) median probe S_res, (c) number of edges that pass all five core criteria.
The dashed line is the T-SAE on B0 -> B1.

Reads
    outputs/gemma-2-2b/layer_12/sparsity_sweep_l0_91_40_20.json   (validation/sparsity_sweep_gemma_l12.py)
    outputs/gemma-2-2b-tsae/layer_12/second_pass.json             (T-SAE S_res)
    outputs/paper_figuers/survival_funnel.json                    (T-SAE edges passing all five)
    gemma-2-2b-tsae/layer_12/exp0_stats.pt under --stats-root     (T-SAE negative-gain share;
        gitignored, on the Hub. Without it the panel (a) reference line is left out.)
"""

from __future__ import annotations

import argparse
import statistics
from pathlib import Path

import numpy as np

import config as C
from reporting.make_metric_ridges import GRID, PAPER_DIR, edge_frame, load_json, load_stats, style

SWEEP = C.OUT_DIR / "gemma-2-2b" / "layer_12" / "sparsity_sweep_l0_91_40_20.json"
TSAE = C.OUT_DIR / "gemma-2-2b-tsae" / "layer_12"
PAIRS = ["0->1", "1->2", "2->3", "3->4"]
LIGHT, DARK, PURPLE, ORANGE = "#9DC3E6", "#0072B2", "#6A3D9A", "#E69F00"
REGIMES = [("jumprelu_L0_91", "Export", LIGHT), ("calibrated_L0_40", "Calib.", DARK),
           ("calibrated_L0_20", "Matched", PURPLE)]


def tsae_reference(stats_root: Path) -> dict:
    sp = load_json(TSAE / "second_pass.json")["0->1"]["sres"]
    ref = {"median_sres": statistics.median(e["s_res"] for e in sp["edges"]),
           "frac_neg_either_gain": None, "five_gate": None}
    funnel = PAPER_DIR / "survival_funnel.json"
    if funnel.exists():
        ref["five_gate"] = load_json(funnel)["data"]["tsae_gemma"]["counts"][-1]
    p = stats_root / "gemma-2-2b-tsae" / "layer_12" / "exp0_stats.pt"
    if p.exists():
        f = edge_frame(load_stats(p))
        ref["frac_neg_either_gain"] = float((f["min_gain"][f["cand"]] < 0).double().mean())
    else:
        print(f"note: {p} not found, panel (a) has no T-SAE line")
    return ref


def _five_gate(sweep: dict, regime: str, pair: str) -> int:
    """Edges passing all five core criteria. Read from exact_5gate_funnels when the file
    carries it, else from the per-pair funnel the sweep script writes."""
    g = sweep.get("exact_5gate_funnels")
    return (g[regime][pair] if g else sweep[regime]["pairs"][pair]["five_gate_funnel"])[-1]


def write_figure(sweep: dict, ref: dict, out: Path) -> Path:
    plt = style()
    fig, axes = plt.subplots(1, 3, figsize=(10.3, 3.4))
    x = np.arange(len(PAIRS))
    w = 0.26
    tsae_l0 = "$L_0 = 20.0$"
    panels = [
        (lambda r, p: 100 * sweep[r]["pairs"][p]["frac_neg_either_gain"],
         "(a) Negative ablation gain (%)", "% of candidate edges", (0, 97),
         None if ref["frac_neg_either_gain"] is None else 100 * ref["frac_neg_either_gain"],
         f"T-SAE ({tsae_l0})", "upper left"),
        (lambda r, p: sweep[r]["pairs"][p]["median_sres"],
         "(b) Continuous probe $S_{\\mathrm{res}}$", "Median continuous $S_{\\mathrm{res}}$", (0, 0.36),
         ref["median_sres"], f"T-SAE ({ref['median_sres']:.3f})", "upper left"),
        (lambda r, p: _five_gate(sweep, r, p),
         "(c) Volume of confirmed 5-gate edges", "All-5-gate surviving edges (count)", (0, 640),
         ref["five_gate"], f"T-SAE 5-gate survivors ({ref['five_gate']})", "upper right"),
    ]
    for ax, (val, title, ylab, ylim, rv, rlab, loc) in zip(axes, panels):
        handles = []
        if rv is not None:
            handles.append(ax.axhline(rv, color=ORANGE, ls="--", lw=1.8, zorder=1, label=rlab))
        for i, (reg, name, col) in enumerate(REGIMES):
            handles.append(ax.bar(x + (i - 1) * w, [val(reg, p) for p in PAIRS], w, color=col, zorder=2,
                                  label=f"{name} ($L_0 = {sweep[reg]['L0']:.1f}$)"))
        ax.legend(handles=handles, frameon=True, framealpha=0.9, edgecolor="none", fontsize=7.5, loc=loc)
        ax.set_xticks(x)
        ax.set_xticklabels([p.replace("->", "→") for p in PAIRS])
        ax.set_ylim(*ylim)
        ax.set_ylabel(ylab)
        ax.set_title(title, loc="left", fontweight="bold", fontsize=10)
        ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    fig.tight_layout(w_pad=2.0)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "matryoshka_L0_91_vs_40.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--stats-root", type=Path, default=C.OUT_DIR,
                    help="folder holding the stage-01 statistics, laid out like outputs/")
    ap.add_argument("--out", type=Path, default=PAPER_DIR)
    a = ap.parse_args()
    sweep = load_json(SWEEP)
    ref = tsae_reference(a.stats_root)
    print("T-SAE reference", ref)
    print("wrote", write_figure(sweep, ref, a.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
