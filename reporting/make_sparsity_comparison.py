"""
Matryoshka gemma-2-2b L12 at the exported JumpReLU threshold (L0 = 90.6) against the threshold
calibrated to the training target k = 40 (L0 = 40.0), on all four adjacent block pairs.

    python3 -m reporting.make_sparsity_comparison [--stats-root DIR] [--out DIR]

Output: matryoshka_L0_91_vs_40.png under outputs/paper_figuers/ (or --out).

Panels: (a) share of candidate edges with a negative parent or child reconstruction gain,
(b) median probe S_res, (c) share of probe-scored edges passing the top-5 rank check.
The dashed line is the T-SAE on B0 -> B1.

Reads
    outputs/gemma-2-2b/layer_12/sparsity_sweep_l0_91_40_20.json   (validation/sparsity_sweep_gemma_l12.py)
    outputs/gemma-2-2b-tsae/layer_12/second_pass.json             (T-SAE S_res and rank pass)
    gemma-2-2b-tsae/layer_12/exp0_stats.pt under --stats-root     (T-SAE negative-gain share;
        gitignored, on the Hub. Without it the panel (a) reference line is left out.)
"""

from __future__ import annotations

import argparse
import statistics
from pathlib import Path

import numpy as np

import config as C
from reporting.make_metric_ridges import INK, MUTED, GRID, PAPER_DIR, edge_frame, load_json, load_stats, style

SWEEP = C.OUT_DIR / "gemma-2-2b" / "layer_12" / "sparsity_sweep_l0_91_40_20.json"
TSAE = C.OUT_DIR / "gemma-2-2b-tsae" / "layer_12"
PAIRS = ["0->1", "1->2", "2->3", "3->4"]
LIGHT, DARK, ORANGE = "#9DC3E6", "#0072B2", "#E69F00"


def tsae_reference(stats_root: Path) -> dict:
    sp = load_json(TSAE / "second_pass.json")["0->1"]["sres"]
    ref = {"median_sres": statistics.median(e["s_res"] for e in sp["edges"]),
           "sres_frac_pass": sp["frac_pass"], "frac_neg_either_gain": None}
    p = stats_root / "gemma-2-2b-tsae" / "layer_12" / "exp0_stats.pt"
    if p.exists():
        f = edge_frame(load_stats(p))
        ref["frac_neg_either_gain"] = float((f["min_gain"][f["cand"]] < 0).double().mean())
    else:
        print(f"note: {p} not found, panel (a) has no T-SAE line")
    return ref


def write_figure(sweep: dict, ref: dict, out: Path) -> Path:
    plt = style()
    hi, lo = sweep["jumprelu_L0_91"], sweep["calibrated_L0_40"]
    l_hi, l_lo = f"{hi['L0']:.1f}", f"{lo['L0']:.1f}"
    fig, axes = plt.subplots(1, 3, figsize=(9.45, 3.06))
    x = np.arange(len(PAIRS))
    w = 0.34
    panels = [
        ("frac_neg_either_gain", 100, "(a) Negative reconstruction gain", "% of candidate edges",
         (f"JumpReLU export (L0 = {l_hi})", f"Calibrated k = 40 (L0 = {l_lo})"),
         lambda v: f"T-SAE B0→B1 ({v:.1f}%)", (0, 97)),
        ("median_sres", 1, "(b) Median probe $S_{\\mathrm{res}}$", "median $S_{\\mathrm{res}}$",
         (f"JumpReLU (L0 = {l_hi})", f"Calibrated (L0 = {l_lo})"),
         lambda v: f"T-SAE B0→B1 ({v:.2f})", (0, 0.39)),
        ("sres_frac_pass", 100, "(c) Probe rank check pass rate", "% passing top-5 rank check",
         None, lambda v: f"T-SAE B0→B1 ({v:.1f}%)", (0, 73)),
    ]
    for ax, (key, scale, title, ylab, labels, ref_lab, ylim) in zip(axes, panels):
        a = [hi["pairs"][p][key] * scale for p in PAIRS]
        b = [lo["pairs"][p][key] * scale for p in PAIRS]
        handles = []
        if ref[key] is not None:
            handles.append(ax.axhline(ref[key] * scale, color=ORANGE, ls="--", lw=1.8, zorder=1,
                                      label=ref_lab(ref[key] * scale)))
        b1 = ax.bar(x - w / 2, a, w, color=LIGHT, zorder=2, label=labels[0] if labels else None)
        b2 = ax.bar(x + w / 2, b, w, color=DARK, zorder=2, label=labels[1] if labels else None)
        if labels:
            handles += [b1, b2]
        ax.legend(handles=handles, frameon=False, fontsize=7.5, loc="upper right" if key == "frac_neg_either_gain" else "upper left")
        ax.set_xticks(x)
        ax.set_xticklabels([p.replace("->", "→") for p in PAIRS])
        ax.set_ylim(*ylim)
        ax.set_ylabel(ylab)
        ax.set_title(title, loc="left", fontweight="bold", fontsize=10)
        ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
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
