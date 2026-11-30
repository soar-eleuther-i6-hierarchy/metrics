"""
Raw per-edge metric distributions, block pair B0 -> B1, for every source in the paper.

    python3 -m reporting.make_metric_ridges [--stats-root DIR] [--out DIR]

Output: raw_metric_ridges_complete.png under outputs/paper_figuers/ (or --out).

Six panels, one ridge per source (Matryoshka toy, T-SAE toy over 3 seeds, Matryoshka PCFG over
12 runs, Matryoshka gemma-2-2b L12, T-SAE gemma-2-2b L12). No thresholds are applied beyond
the edge definition itself:
    (a) coverage R = P(p | c) on all supported pairs (both endpoints and the pair supported)
    (b) parent firing rate P(p) on candidate edges
    (c) PMI on candidate edges
    (d) rare-token survival on candidate edges where it is measurable
    (e) min(parent gain, child gain) on candidate edges, log10, clamped at 1e-4
    (f) probe alignment S_res with unit-norm decoder rows, on probe-scored edges

Reads
    stage-01 statistics (exp0_stats.pt, toy_stats.pt) under --stats-root, default
    outputs/. They are gitignored; download them from the Hub (see config.HF_STATS_DATASET).
    pcfg-matryoshka/fmt_*/w_dec.pt under --stats-root, for the PCFG unit-norm S_res.
    second_pass.json of each gemma and PCFG run, and outputs/toy-temporal/toy_probe/*.json.

S_res scale: each decoder row at unit norm. The two gemma checkpoints already have unit-norm
rows, so their stored values are used. PCFG rows are not, so each stored correlation is divided
by its decoder row norm. Toys use `s_res_unit` from validation/probe_trained_toys.py.

This module also holds the per-edge helpers the other figure scripts import.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

import numpy as np
import torch

import config as C
from metrics import (coverage_legs, edge_reconstruction_condition, frequency_controlled_coverage,
                     independence_scores, keep_edges)
from run_metrics import block_selector

PAPER_DIR = C.OUT_DIR / "paper_figuers"
TOY_RUNS = {"matryoshka_toy": ["matryoshka_toy"], "tsae_toy": ["tsaeip_s0", "tsaeip_s1", "tsaeip_s2"]}

# Same colour slots as make_pure_metrics.SOURCES; PCFG uses the light blue of the paper figures.
COL = {"matryoshka_toy": "#009E73", "tsae_toy": "#CC79A7", "matryoshka_pcfg": "#56B4E9",
       "matryoshka_gemma": "#0072B2", "tsae_gemma": "#E69F00"}
LABEL = {"matryoshka_toy": "Matryoshka, toy", "tsae_toy": "T-SAE, toy (3 seeds)",
         "matryoshka_pcfg": "Matryoshka, PCFG", "matryoshka_gemma": "Matryoshka, gemma",
         "tsae_gemma": "T-SAE, gemma"}
ORDER = ["matryoshka_toy", "tsae_toy", "matryoshka_pcfg", "matryoshka_gemma", "tsae_gemma"]
INK, MUTED, GRID = "#2B2B33", "#5A6B7B", "#E6E8EB"
ORTHO_CEILING = 1 / math.sqrt(2)     # S_res ceiling for orthogonal parent and child


# ----------------------------------------------------------------------------- data helpers

def load_json(path: Path):
    return json.loads(Path(path).read_text())


def load_stats(path: Path) -> dict:
    if not Path(path).exists():
        raise SystemExit(f"missing {path}\n  download the stage-01 statistics from "
                         f"huggingface.co/datasets/{C.HF_STATS_DATASET} and pass --stats-root")
    return torch.load(path, map_location="cpu", weights_only=False)


def stats_paths(root: Path) -> dict:
    """Where each source's statistics live under one root."""
    return {
        "matryoshka_toy": [root / "toy-temporal/pipeline" / r / "toy_stats.pt" for r in TOY_RUNS["matryoshka_toy"]],
        "tsae_toy": [root / "toy-temporal/pipeline" / r / "toy_stats.pt" for r in TOY_RUNS["tsae_toy"]],
        "matryoshka_pcfg": sorted((root / "pcfg-matryoshka").glob("fmt_*/exp0_stats.pt")),
        "matryoshka_gemma": [root / "gemma-2-2b/layer_12/exp0_stats.pt"],
        "tsae_gemma": [root / "gemma-2-2b-tsae/layer_12/exp0_stats.pt"],
    }


def edge_frame(stats: dict, key: str = "0->1") -> dict:
    """Per-pair quantities [P, C] for one block pair, with the functions run_metrics.py uses."""
    i, j = map(int, key.split("->"))
    fire = stats["fire_count"].double()
    total = int(stats["total_tokens"])
    sel = block_selector(stats)
    fp, fc = fire[sel(i)], fire[sel(j)]
    co = stats["cofire"][key].double()
    R, F = coverage_legs(co, fp, fc)
    supported = keep_edges(R, fp, fc, 0.0, C.MIN_FIRE_COUNT, cofire=co, min_joint=C.MIN_JOINT)
    cand = keep_edges(R, fp, fc, C.EDGE_TAU, C.MIN_FIRE_COUNT, cofire=co, min_joint=C.MIN_JOINT)
    pmi = independence_scores(co, fp, fc, total, C.MIN_JOINT)["pmi"]
    rec = edge_reconstruction_condition(stats["err_sum_c"][j].double(), stats["g_parent_sum"][key].double(),
                                        stats["g_child_sum"][j].double(), C.RECON_REL_GAIN_MIN)
    surv = frequency_controlled_coverage(stats["cofire_by_bucket"][key].double(),
                                         stats["fire_c_by_bucket"][j].double(), cand,
                                         min_fire_low=C.FREQ_MIN_FIRE_LOW)["survival"]
    return {"R": R, "supported": supported, "cand": cand, "pmi": pmi,
            "parent_rate": (fp / total)[:, None].expand_as(R), "survival": surv,
            "min_gain": torch.minimum(rec["parent_gain"], rec["child_gain"])}


def per_edge(stats: dict, key: str = "0->1") -> dict:
    """Flat lists of the raw metrics for one run."""
    f = edge_frame(stats, key)
    m = f["cand"]
    surv = f["survival"][m]
    return {"coverage": f["R"][f["supported"]].tolist(),
            "parent_rate": f["parent_rate"][m].tolist(),
            "pmi": f["pmi"][m].tolist(),
            "survival": surv[~torch.isnan(surv)].tolist(),
            "min_gain": f["min_gain"][m].tolist()}


def sres_edges(second_pass: Path, key: str = "0->1") -> list:
    d = load_json(second_pass)[key]
    return (d.get("sres") or d)["edges"]


def unit_sres_pcfg(run_dir: Path, second_pass: Path, key: str = "0->1") -> list:
    """PCFG S_res with decoder rows at unit norm: each correlation over its row norm."""
    W = torch.load(run_dir / "w_dec.pt", map_location="cpu", weights_only=False)
    W = W if torch.is_tensor(W) else W["W_dec"]
    norm = W.float().norm(dim=1)
    return [min(e["parent_corr"] / float(norm[e["parent"]]), e["child_corr"] / float(norm[e["child"]]))
            for e in sres_edges(second_pass, key)]


def unit_sres_toy(run: str) -> list:
    """Toy S_res (unit norm) on the testable candidate edges."""
    pairs = load_json(C.OUT_DIR / "toy-temporal" / "toy_probe" / f"{run}.json")["pairs"]
    return [p["s_res_unit"] for p in pairs if p["candidate"] and p["testable"]]


def collect(stats_root: Path) -> dict:
    """{source: {metric: [values]}} pooled over runs, block pair B0 -> B1."""
    out = {}
    for src, paths in stats_paths(stats_root).items():
        pooled: dict[str, list] = {}
        for p in paths:
            st = load_stats(p)
            for k, v in per_edge(st).items():
                pooled.setdefault(k, []).extend(v)
            del st
        out[src] = pooled
    for src, runs in TOY_RUNS.items():
        out[src]["sres"] = [v for r in runs for v in unit_sres_toy(r)]
    out["matryoshka_pcfg"]["sres"] = [
        v for d in sorted((stats_root / "pcfg-matryoshka").glob("fmt_*"))
        for v in unit_sres_pcfg(d, C.OUT_DIR / "pcfg-matryoshka" / d.name / "second_pass.json")]
    out["matryoshka_gemma"]["sres"] = [e["s_res"] for e in sres_edges(C.OUT_DIR / "gemma-2-2b/layer_12/second_pass.json")]
    out["tsae_gemma"]["sres"] = [e["s_res"] for e in sres_edges(C.OUT_DIR / "gemma-2-2b-tsae/layer_12/second_pass.json")]
    return out


# ----------------------------------------------------------------------------- figure

def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#C9CDD2", "text.color": INK,
                         "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                         "figure.facecolor": "white", "savefig.facecolor": "white"})
    return plt


# (metric, title, subtitle, bins, x-range, transform, median format)
PANELS = [
    ("coverage", "(a) Coverage $R = P(p\\mid c)$", "all supported pairs", np.linspace(0, 1, 61), (0, 1), None, "{:.2f}"),
    ("parent_rate", "(b) Parent firing rate $P(p)$", "candidate edges", np.linspace(0, 1, 61), (0, 1), None, "{:.2f}"),
    ("pmi", "(c) Independence lift, PMI (nats)", "candidate edges", np.linspace(-0.5, 7, 61), (-0.5, 7), None, "{:.2f}"),
    ("survival", "(d) Rare-token survival $R_{\\mathrm{rare}}/R_{\\mathrm{all}}$", "testable candidate edges",
     np.linspace(0, 1.5, 61), (0, 1.5), None, "{:.2f}"),
    ("min_gain", "(e) Min(parent, child) ablation gain", "candidate edges ($\\log_{10}$ clamped at $10^{-4}$)",
     np.linspace(-4, 2.6, 61), (-4, 2.6), "log", "{:.2f}"),
    ("sres", "(f) Probe alignment $S_{\\mathrm{res}}$ (unit-norm)", "probe-scored edges",
     np.linspace(-0.15, 0.75, 61), (-0.15, 0.75), None, "{:.2f}"),
]


def _panel(ax, data, metric, title, sub, bins, xr, transform, fmt, show_labels):
    n_rows = len(ORDER)
    for r, src in enumerate(ORDER):
        vals = np.asarray(data[src].get(metric, []), dtype=float)
        vals = vals[np.isfinite(vals)]
        y0 = (n_rows - 1 - r) * 1.0
        if show_labels:
            ax.text(-0.02, y0 + 0.25, LABEL[src], transform=ax.get_yaxis_transform(), ha="right",
                    va="center", fontsize=10.5, color=INK)
        if vals.size == 0:
            continue
        med = float(np.median(vals))
        x = np.log10(np.clip(vals, 1e-4, None)) if transform == "log" else np.clip(vals, xr[0], xr[1])
        h, edges = np.histogram(x, bins=bins)
        h = h / h.max() * 0.78 if h.max() else h
        ax.fill_between(edges, y0, np.r_[h, h[-1]] + y0, step="post", color=COL[src], alpha=0.75, lw=0, zorder=2)
        ax.step(edges, np.r_[h, h[-1]] + y0, where="post", color=COL[src], lw=1.2, zorder=3)
        ax.plot([edges[0], edges[-1]], [y0, y0], color=COL[src], lw=1.2, zorder=3)
        mx = math.log10(max(med, 1e-4)) if transform == "log" else med
        ax.plot([mx, mx], [y0, y0 + 0.4], color="#1A1A1A", lw=1.8, zorder=4)
        ax.text(1.03, y0 + 0.25, f"n={vals.size:,}\nmed {fmt.format(med)}", transform=ax.get_yaxis_transform(),
                ha="left", va="center", fontsize=9, color=INK)
    ax.set_xlim(*xr)
    ax.set_ylim(-0.05, n_rows - 0.1)
    ax.set_yticks([])
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.set_title(f"{title}\n{sub}", loc="left", fontsize=10.5, fontweight="bold", color=INK)
    if metric == "sres":
        ax.axvline(0, color="#A7ADB5", lw=0.9, ls="--", zorder=1)
        ax.axvline(ORTHO_CEILING, color="#A7ADB5", lw=0.9, ls=":", zorder=1)
    if metric == "pmi":
        ax.set_xticks(range(0, 8))
    if metric == "survival":
        ax.set_xticks(np.arange(0, 1.41, 0.2))
    if transform == "log":
        ax.set_xticks([-4, -2, 0, 2])
        ax.set_xticklabels(["≤$10^{-4}$", "$10^{-2}$", "$10^{0}$", "$10^{2}$"])


def write_figure(data: dict, out: Path) -> Path:
    plt = style()
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 6.4))
    for k, (ax, spec) in enumerate(zip(axes.flat, PANELS)):
        _panel(ax, data, *spec, show_labels=(k % 3 == 0))
    fig.subplots_adjust(left=0.11, right=0.93, top=0.9, bottom=0.06, wspace=0.42, hspace=0.6)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "raw_metric_ridges_complete.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--stats-root", type=Path, default=C.OUT_DIR,
                    help="folder holding the stage-01 statistics, laid out like outputs/")
    ap.add_argument("--out", type=Path, default=PAPER_DIR)
    a = ap.parse_args()
    data = collect(a.stats_root)
    for src in ORDER:
        print(LABEL[src], {k: (len(v), round(statistics.median(v), 3)) for k, v in data[src].items() if v})
    print("wrote", write_figure(data, a.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
