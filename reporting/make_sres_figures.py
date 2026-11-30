#!/usr/bin/env python3
"""S_res on one scale for every source, with the toy rows included.

    python3 -m reporting.make_sres_figures [--out DIR] [--tsae-ckpt PATH]

Reads (all block pair B0 -> B1):
  toys     outputs/toy-temporal/toy_probe/*.json         (validation/probe_trained_toys.py)
  PCFG     outputs/pcfg-matryoshka/fmt_*/second_pass.json + w_dec.pt   (12 runs)
  gemma    outputs/gemma-2-2b/layer_12/second_pass.json             (Matryoshka)
           outputs/gemma-2-2b-tsae/layer_12/second_pass.json        (T-SAE)
w_dec.pt files are gitignored; they come with the stage-01 statistics on the Hub
(see the README).

S_res is put on one scale: each decoder row at unit norm. The gemma rows already are
(Matryoshka L12 and T-SAE L12 norms are 1.0000), so their values are used as stored.
PCFG rows are not (about 1.15 to 1.98), so each stored correlation is divided by its
decoder norm. Toys use `s_res_unit` from probe_trained_toys.py.

Writes:
  <out>/sres_by_source.png        every source on one axis, one dot per edge
  <out>/sres_toy_raw_vs_unit.png  why the toy numbers need the unit-norm scale
  outputs/toy-temporal/toy_probe/sres_by_source.json   the numbers behind both
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from safetensors import safe_open  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402
from reporting.make_pure_metrics import PAPER_DIR  # noqa: E402

OUT = C.OUT_DIR
PROBE_DIR = OUT / "toy-temporal" / "toy_probe"

# same slots and colours as reporting/make_pure_metrics.SOURCES
COL = {"matryoshka_gemma": "#0072B2", "tsae_gemma": "#E69F00", "matryoshka_toy": "#009E73",
       "tsae_toy": "#CC79A7", "matryoshka_pcfg": "#D55E00"}
GREY, INK, MUTED, GRID = "#A7ADB5", "#2B2B33", "#5A6B7B", "#E6E8EB"


def edges(path: Path):
    d = json.loads(path.read_text())["0->1"]
    return (d.get("sres") or d)["edges"]


def toy_rows():
    runs = {"matryoshka_toy": ["matryoshka_toy"], "tsae_toy": ["tsaeip_s0", "tsaeip_s1", "tsaeip_s2"]}
    out = {}
    for key, names in runs.items():
        true_c, false_c, non, raw_c = [], [], [], []
        for n in names:
            for p in json.loads((PROBE_DIR / f"{n}.json").read_text())["pairs"]:
                if not p["testable"]:
                    continue
                if p["candidate"]:
                    (true_c if p["true_edge"] else false_c).append(p["s_res_unit"])
                    raw_c.append(p["s_res_raw"])
                else:
                    non.append(p["s_res_unit"])
        out[key] = {"candidates_true": true_c, "candidates_false": false_c,
                    "non_candidates": non, "candidates_raw": raw_c}
    return out


def pcfg_row():
    vals, raw = [], []
    for run in sorted(OUT.glob("pcfg-matryoshka/fmt_*")):
        W = torch.load(run / "w_dec.pt", map_location="cpu", weights_only=False)
        W = W if torch.is_tensor(W) else W["W_dec"]
        norm = W.float().norm(dim=1)
        for e in edges(run / "second_pass.json"):
            vals.append(min(e["parent_corr"] / float(norm[e["parent"]]),
                            e["child_corr"] / float(norm[e["child"]])))
            raw.append(e["s_res"])
    return vals, raw


def check_unit(path: Path, key: str, loader):
    W = loader(path, key)
    n = W.float().norm(dim=1)
    return float(n.min()), float(n.max())


def gemma_norms(tsae_ckpt: Path | None):
    """Decoder row norms of the two released gemma SAEs, recorded in the summary only.
    Returns None for a checkpoint that is not available locally."""
    out = {"matryoshka_gemma": None, "tsae_gemma": None}
    snaps = list(Path.home().glob(".cache/huggingface/hub/models--chanind--gemma-2-2b-batch-topk-"
                                  "matryoshka-saes-w-32k-l0-40/snapshots/*/standard/"
                                  "blocks.12.hook_resid_post"))
    if snaps:
        with safe_open(str(snaps[0] / "sae_weights.safetensors"), "pt") as f:
            nm = f.get_tensor("W_dec").float().norm(dim=1)
        out["matryoshka_gemma"] = [float(nm.min()), float(nm.max())]
    if tsae_ckpt and tsae_ckpt.exists():
        nt = torch.load(tsae_ckpt, map_location="cpu", weights_only=False)["W_dec"].float().norm(dim=1)
        out["tsae_gemma"] = [float(nt.min()), float(nt.max())]
    return out


def style():
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#D8DBE0", "text.color": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": INK,
                         "figure.facecolor": "white", "savefig.facecolor": "white"})


def strip(ax, y, vals, col, rng, s=14, alpha=0.55, marker="o", spread=0.16, z=3, edge="white"):
    if not vals:
        return
    jy = y + rng.uniform(-spread, spread, len(vals))
    ax.scatter(vals, jy, s=s, color=col, alpha=alpha, marker=marker, edgecolor=edge if marker == "o" else None,
               linewidth=0.4, zorder=z)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=PAPER_DIR, help="directory for the PNGs")
    ap.add_argument("--tsae-ckpt", type=Path,
                    default=Path(__file__).resolve().parents[2] / "data" / "temporal-saes-gemma-l12" / "ae.pt",
                    help="T-SAE ae.pt (default: data/ in the parent repository), only to record "
                         "its decoder norms")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    style()
    rng = np.random.default_rng(0)
    toys = toy_rows()
    pcfg, pcfg_raw = pcfg_row()
    mg = [e["s_res"] for e in edges(OUT / "gemma-2-2b" / "layer_12" / "second_pass.json")]
    tg = [e["s_res"] for e in edges(OUT / "gemma-2-2b-tsae" / "layer_12" / "second_pass.json")]
    norms = gemma_norms(args.tsae_ckpt)

    rows = [  # top to bottom
        ("matryoshka_toy", "Matryoshka, toy", toys["matryoshka_toy"]["candidates_true"]
         + toys["matryoshka_toy"]["candidates_false"]),
        ("tsae_toy", "T-SAE, toy (3 seeds)", toys["tsae_toy"]["candidates_true"]
         + toys["tsae_toy"]["candidates_false"]),
        ("matryoshka_pcfg", "Matryoshka, PCFG (12 runs)", pcfg),
        ("matryoshka_gemma", "Matryoshka, gemma-2-2b L12", mg),
        ("tsae_gemma", "T-SAE, gemma-2-2b L12", tg),
    ]

    fig, ax = plt.subplots(figsize=(7.0, 3.6))
    n_rows = len(rows)
    summary = {}
    for i, (key, label, vals) in enumerate(rows):
        y = n_rows - 1 - i
        if key in toys:   # toy non-edges in grey, behind; false candidates as crosses
            strip(ax, y, toys[key]["non_candidates"], GREY, rng, s=12, alpha=0.7, z=2)
            strip(ax, y, toys[key]["candidates_true"], COL[key], rng, s=22, alpha=0.9)
            strip(ax, y, toys[key]["candidates_false"], INK, rng, s=34, alpha=1.0, marker="x", z=4)
        else:
            strip(ax, y, vals, COL[key], rng, s=9, alpha=0.35)
        med = statistics.median(vals)
        ax.plot([med, med], [y - 0.3, y + 0.3], color=INK, lw=1.6, zorder=5)
        ax.annotate(f"n = {len(vals):,}\nmedian {med:.3f}", (1.0, y), xycoords=("axes fraction", "data"),
                    xytext=(6, 0), textcoords="offset points", va="center", fontsize=7.5, color=MUTED)
        summary[key] = {"label": label, "n": len(vals), "median": med,
                        "q25": float(np.percentile(vals, 25)), "q75": float(np.percentile(vals, 75))}

    ax.set_yticks(range(n_rows))
    ax.set_yticklabels([r[1] for r in rows][::-1])
    for t, (key, _, _) in zip(ax.get_yticklabels(), rows[::-1]):
        t.set_color(INK)
    ax.axvline(0, color="#C9CDD2", lw=0.8, zorder=1)
    ax.axvline(1 / np.sqrt(2), color="#C9CDD2", lw=0.8, ls=":", zorder=1)
    ax.text(1 / np.sqrt(2), n_rows - 0.45, "0.707: ceiling for\northogonal parent and child", fontsize=7,
            color=MUTED, ha="center", va="bottom")
    ax.set_xlim(-0.1, 0.8)
    ax.set_ylim(-0.6, n_rows - 0.1 + 0.45)
    ax.set_xlabel("continuous probe score $S_{\\mathrm{res}}$ (unit-norm decoders), block pair B0 → B1")
    ax.grid(axis="x", color=GRID, lw=0.8, zorder=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
    handles = [
        plt.Line2D([], [], ls="", marker="o", ms=5, color=MUTED, label="candidate edge (colour = source)"),
        plt.Line2D([], [], ls="", marker="o", ms=5, color=GREY, label="toy pair that is not a candidate"),
        plt.Line2D([], [], ls="", marker="x", ms=6, color=INK, label="toy candidate that is not a true edge"),
        plt.Line2D([], [], color=INK, lw=1.6, label="median of the candidates"),
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.45, -0.2), ncol=2, frameon=False,
              fontsize=7.5)
    fig.tight_layout()
    fig.savefig(args.out / "sres_by_source.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # raw vs unit on the toys
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.0), sharey=True)
    for ax, tag in zip(axes, ("raw", "unit")):
        for j, key in enumerate(("matryoshka_toy", "tsae_toy")):
            v = toys[key]["candidates_raw"] if tag == "raw" else (toys[key]["candidates_true"]
                                                                 + toys[key]["candidates_false"])
            strip(ax, 1 - j, v, COL[key], rng, s=22, alpha=0.9)
            m = statistics.median(v)
            ax.plot([m, m], [1 - j - 0.3, 1 - j + 0.3], color=INK, lw=1.6, zorder=5)
            ax.annotate(f"{m:.2f}", (m, 1 - j + 0.32), ha="center", va="bottom", fontsize=7.5, color=INK)
        ax.set_title("as the pipeline computes it (raw decoders)" if tag == "raw"
                     else "decoder rows scaled to unit norm", fontsize=8.5, color=INK)
        ax.set_xlim(0, 1.45)
        ax.grid(axis="x", color=GRID, lw=0.8, zorder=0)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks([0, 1])
    axes[0].set_yticklabels(["T-SAE, toy\n(3 seeds)", "Matryoshka, toy"])
    axes[0].set_ylim(-0.6, 1.8)
    fig.supxlabel("$S_{\\mathrm{res}}$ on toy candidate edges", fontsize=8.5, color=INK, y=-0.04)
    fig.tight_layout()
    fig.savefig(args.out / "sres_toy_raw_vs_unit.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    summary["decoder_norms"] = {**norms, "pcfg_note": "PCFG divided by each run's own w_dec.pt row norms"}
    summary["pcfg_raw_median"] = statistics.median(pcfg_raw)
    summary["toy_raw_median"] = {k: statistics.median(toys[k]["candidates_raw"]) for k in toys}
    summary["toys"] = {k: {kk: len(vv) for kk, vv in v.items()} for k, v in toys.items()}
    (PROBE_DIR / "sres_by_source.json").write_text(json.dumps(summary, indent=1))
    for k, v in summary.items():
        print(k, v)


if __name__ == "__main__":
    main()
