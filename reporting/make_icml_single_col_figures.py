"""
Single-column ICML figures for the PCFG diagnostics and Gemma-2-2B layer-12 confound audit.

    python3 -m reporting.make_icml_single_col_figures [--stats-root DIR] [--out DIR]

Outputs under outputs/paper_figuers/ (or --out):
    pcfg_single_col.png   2x1 single-column PCFG delimiter sweep and deeper-block inactivity
    gemma_single_col.png  2x2 single-column Gemma-2-2B base-rate, #44/#114 hub, probe-gap,
                          and JumpReLU sparsity-sweep panels

Reads the same committed JSON reports and stage-01 .pt statistics as
reporting/make_pcfg_confounds.py and reporting/make_architecture_comparison.py.
"""

from __future__ import annotations

import argparse
import statistics
from pathlib import Path

import numpy as np

import config as C
from reporting.make_metric_ridges import GRID, INK, PAPER_DIR, edge_frame, load_json, load_stats, sres_edges, style
from reporting.make_pcfg_confounds import (
    BLUE,
    ORANGE,
    PINK,
    RED,
    candidates_by_pair,
    dead_by_child_block,
    hub_rates,
    sweep_by_density,
)

G12 = C.OUT_DIR / "gemma-2-2b" / "layer_12"
T12 = C.OUT_DIR / "gemma-2-2b-tsae" / "layer_12"
SWEEP = G12 / "sparsity_sweep_l0_91_40_20.json"
PER_EDGE = G12 / "sparsity_sweep_per_edge.json"
TOY_PROBE = C.OUT_DIR / "toy-temporal" / "toy_probe" / "matryoshka_toy.json"
PAIRS = ["0->1", "1->2", "2->3", "3->4"]
PAIR_COL = {"0->1": "#0072B2", "1->2": "#009E73", "2->3": "#CC79A7", "3->4": "#6A3D9A"}
AMBER, GREEN, GREY, LIGHT = "#E69F00", "#009E73", "#8A94A6", "#7FB2DA"


def _rates(stats) -> np.ndarray:
    return (stats["fire_count"].double() / int(stats["total_tokens"])).numpy()


def _sres_points(stats, second_pass: Path, key: str):
    rate = _rates(stats)
    edges = sres_edges(second_pass, key)
    return np.array([rate[x["parent"]] for x in edges]), np.array([x["s_res"] for x in edges])


def _resolve_stats(stats_root: Path, rel_path: str) -> Path:
    candidate = stats_root / rel_path
    if candidate.exists():
        return candidate
    fallback = C.OUT_DIR / rel_path
    if fallback.exists():
        return fallback
    raise FileNotFoundError(f"Could not find {rel_path} under {stats_root} or {C.OUT_DIR}")


def write_pcfg_single_col(stats_root: Path, out: Path) -> Path:
    plt = style()
    plt.rcParams.update({
        "font.size": 8.0,
        "axes.titlesize": 8.4,
        "axes.labelsize": 7.9,
        "xtick.labelsize": 7.3,
        "ytick.labelsize": 7.3,
        "legend.fontsize": 7.0,
    })

    sweep = sweep_by_density()
    cands = candidates_by_pair()
    dead = dead_by_child_block(stats_root)

    fig, axes = plt.subplots(2, 1, figsize=(3.35, 3.45), gridspec_kw={"hspace": 0.50})

    # (a) PCFG delimiter sweep
    ax = axes[0]
    dens = sorted(sweep)
    x = np.arange(len(dens))
    for key, col, mk, lab, dx in (
        ("freq", ORANGE, "o", "Fail rare-token (%)", -0.05),
        ("probe", BLUE, "s", "Pass probe rank (%)", 0.05),
    ):
        m = [statistics.mean(sweep[d][key]) for d in dens]
        sd = [statistics.stdev(sweep[d][key]) for d in dens]
        ax.errorbar(x + dx, m, yerr=sd, color=col, marker=mk, ms=4.8, lw=1.6, capsize=2.5, label=lab, zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels(dens)
    ax.set_xlabel("Formatting-delimiter token share", labelpad=2)
    ax.set_ylabel("% of B0→B1 candidates")
    ax.set_ylim(-2, 31)
    ax.legend(frameon=False, loc="upper left", handlelength=1.6)
    ax.set_title("(a) PCFG delimiter sweep (3 seeds / level)", fontweight="bold", pad=4)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color=GRID, lw=0.7, zorder=0)

    # (b) Deeper PCFG blocks rarely fire
    ax = axes[1]
    pairs = sorted(cands, key=lambda p: int(p.split("->")[0]))
    xb = np.arange(len(pairs))
    vals = [cands[p] for p in pairs]
    bars = ax.bar(xb, vals, 0.56, color=BLUE, alpha=0.86, zorder=2, label="Candidates")
    for xi, v in zip(xb, vals):
        if 20 <= v < max(vals):
            ax.text(xi, v / 1.7, f"{v}", ha="center", va="center", fontsize=7.0, fontweight="bold", color="white")
        else:
            ax.text(xi, v * 1.28, f"{v}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=INK)
    ax.set_yscale("log")
    ax.set_ylim(0.8, max(vals) * 6.5)
    ax.set_xticks(xb)
    ax.set_xticklabels([f"B{p.split('->')[0]}→B{p.split('->')[1]}" for p in pairs], fontsize=6.9)
    ax.set_xlabel("PCFG adjacent block pair", labelpad=2)
    ax.set_ylabel("Candidates (log)")
    ax.set_title("(b) Deeper PCFG blocks remain mostly inactive", fontweight="bold", pad=4)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color=GRID, lw=0.7, zorder=0)

    handles = [bars]
    if dead:
        ax2 = ax.twinx()
        ys = [dead[int(p.split("->")[1])] for p in pairs]
        (ln,) = ax2.plot(xb, ys, color=RED, ls="--", marker="o", lw=1.6, ms=4.3, label="Inactive % (right)")
        ax2.set_ylim(0, 108)
        ax2.set_yticks([0, 25, 50, 75])
        ax2.set_ylabel("Inactive child latents (%)", color=RED)
        ax2.tick_params(axis="y", colors=RED)
        for s in ("top", "left"):
            ax2.spines[s].set_visible(False)
        handles.append(ln)
    ax.legend(handles=handles, frameon=True, framealpha=0.9, loc="upper right", handlelength=1.4, borderpad=0.25)

    out.mkdir(parents=True, exist_ok=True)
    path = out / "pcfg_single_col.png"
    fig.savefig(path, dpi=350, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    return path


def write_gemma_single_col(stats_root: Path, out: Path) -> Path:
    plt = style()
    plt.rcParams.update({
        "font.size": 7.3,
        "axes.titlesize": 7.7,
        "axes.labelsize": 7.2,
        "xtick.labelsize": 6.6,
        "ytick.labelsize": 6.6,
        "legend.fontsize": 6.1,
    })

    st_m = load_stats(_resolve_stats(stats_root, "gemma-2-2b/layer_12/exp0_stats.pt"))
    f_m = edge_frame(st_m, "0->1")
    cov_msae = (f_m["parent_rate"][f_m["supported"]].numpy(), f_m["R"][f_m["supported"]].numpy())
    sp_m = load_json(G12 / "second_pass.json")
    sres_dict = {}
    for k in [p for p in PAIRS if p in st_m["cofire"] and p in sp_m]:
        sres_dict[f"MSAE B{k[0]}→B{k[-1]}"] = (_sres_points(st_m, G12 / "second_pass.json", k), PAIR_COL[k])
    del st_m

    if PER_EDGE.exists():
        pe = load_json(PER_EDGE)
        e34 = pe["jumprelu_L0_91"]["3->4"]
        cand34 = e34["candidates"]
        rate_of = dict(zip(cand34["parent"], cand34["parent_rate"]))
        sres_dict["MSAE B3→B4"] = (
            (np.array([rate_of[x["parent"]] for x in e34["scored"]]),
             np.array([x["s_res"] for x in e34["scored"]])),
            PAIR_COL["3->4"],
        )

    st_t = load_stats(_resolve_stats(stats_root, "gemma-2-2b-tsae/layer_12/exp0_stats.pt"))
    f_t = edge_frame(st_t, "0->1")
    cov_tsae = (f_t["parent_rate"][f_t["supported"]].numpy(), f_t["R"][f_t["supported"]].numpy())
    sres_dict["T-SAE B0→B1"] = (_sres_points(st_t, T12 / "second_pass.json", "0->1"), AMBER)
    del st_t

    toy = load_stats(_resolve_stats(stats_root, "toy-temporal/pipeline/matryoshka_toy/toy_stats.pt"))
    rate_toy = _rates(toy)
    pairs_toy = load_json(TOY_PROBE)["pairs"]
    toy_true = [(rate_toy[p["parent"]], p["R"]) for p in pairs_toy if p["true_edge"]]
    toy_non = [(rate_toy[p["parent"]], p["R"]) for p in pairs_toy if not p["true_edge"]]
    sweep = load_json(SWEEP)
    hubs = hub_rates()

    fig, axes = plt.subplots(2, 2, figsize=(3.48, 3.42), gridspec_kw={"hspace": 0.56, "wspace": 0.45})
    xs = np.logspace(np.log10(3e-4), 0, 200)

    # (a) Base-rate crowding on B0->B1
    ax = axes[0, 0]
    ax.scatter(*cov_msae, s=2.5, color=PAIR_COL["0->1"], alpha=0.25, lw=0, label="MSAE", zorder=2)
    ax.scatter(*cov_tsae, s=2.5, color=AMBER, alpha=0.25, lw=0, label="T-SAE", zorder=2)
    ax.scatter(*zip(*toy_non), s=16, color=GREY, edgecolor="white", lw=0.4, label="Toy non", zorder=4)
    ax.scatter(*zip(*toy_true), s=16, color=GREEN, edgecolor="white", lw=0.4, label="Toy true", zorder=4)
    ax.plot(xs, xs, color=INK, lw=1.0, label="$R=P(p)$", zorder=3)
    ax.axhline(C.EDGE_TAU, color="#555B66", ls=":", lw=0.8, zorder=1)
    ax.annotate("#44,\n#114", xy=(0.95, 0.97), xytext=(0.17, 0.57), fontsize=6.1, fontweight="bold",
                color=INK, bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.86),
                arrowprops=dict(arrowstyle="->", color=INK, lw=0.8))
    ax.set_xscale("log")
    ax.set_xlim(3e-4, 1.35)
    ax.set_xticks([1e-3, 1e-2, 1e-1, 1.0])
    ax.set_ylim(0, 1.06)
    ax.set_xlabel("Parent rate $P(p)$", labelpad=1)
    ax.set_ylabel("Coverage $R$", labelpad=1)
    ax.set_title("(a) B0→B1 base rates", fontweight="bold", pad=3)
    ax.legend(loc="upper left", fontsize=5.7, frameon=True, framealpha=0.90, markerscale=1.4,
              handletextpad=0.3, borderpad=0.2, labelspacing=0.18)
    ax.grid(color=GRID, lw=0.6, zorder=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    # (b) Hub #44 (dense) vs #114 (doc-start)
    ax = axes[0, 1]
    _, r44, r114 = hubs
    short_labels = ["1–\n127", "128–\n511", "512–\n1K", "Code", "Non-\nEN"]
    xh = np.arange(len(short_labels))
    w = 0.37
    ax.bar(xh - w / 2, r44, w, color=BLUE, zorder=2, label="#44 dense")
    ax.bar(xh + w / 2, r114, w, color=PINK, zorder=2, label="#114 start")
    ax.set_xticks(xh)
    ax.set_xticklabels(short_labels, fontsize=5.9)
    ax.set_ylim(0, 134)
    ax.set_yticks([0, 50, 100])
    ax.set_xlabel("Position / domain", labelpad=1)
    ax.set_ylabel("Firing rate (%)", labelpad=1)
    ax.set_title("(b) Hubs #44 vs. #114", fontweight="bold", pad=3)
    ax.legend(loc="upper center", ncol=2, fontsize=5.6, frameon=False,
              columnspacing=0.5, handlelength=0.9, handletextpad=0.25, bbox_to_anchor=(0.5, 1.02))
    ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    # (c) Probe S_res at matched ~1% rate
    ax = axes[1, 0]
    for lab, ((xp, yp), col) in sres_dict.items():
        ax.scatter(xp, yp, s=3.2, color=col, alpha=0.32, lw=0, zorder=2 if lab.startswith("MSAE") else 3)
    t_med = statistics.median(sres_dict["T-SAE B0→B1"][0][1])
    ax.annotate(f"T-SAE ({t_med:.2f})", xy=(0.011, 0.36), xytext=(0.018, 0.56), fontsize=6.1,
                fontweight="bold", color="#A86A00", arrowprops=dict(arrowstyle="->", color="#A86A00", lw=0.8))
    ax.annotate("MSAE B2–4 (0.03)", xy=(0.006, 0.02), xytext=(0.0012, -0.14), fontsize=5.9,
                fontweight="bold", color=PAIR_COL["3->4"], arrowprops=dict(arrowstyle="->", color=PAIR_COL["3->4"], lw=0.8))
    ax.set_xscale("log")
    ax.set_xlim(3e-4, 1.35)
    ax.set_xticks([1e-3, 1e-2, 1e-1, 1.0])
    ax.set_ylim(-0.18, 0.72)
    ax.set_xlabel("Parent rate $P(p)$", labelpad=1)
    ax.set_ylabel("Probe $S_{\\mathrm{res}}$", labelpad=1)
    ax.set_title("(c) Probe gap (~1% rate)", fontweight="bold", pad=3)
    ax.grid(color=GRID, lw=0.6, zorder=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    # (d) Sparsity sweep L0 = 90.6 -> 40 -> 20
    ax = axes[1, 1]
    x = np.arange(len(PAIRS))
    regimes = [
        ("jumprelu_L0_91", "$L_0$=91", LIGHT, "o", "--"),
        ("calibrated_L0_40", "$L_0$=40", "#0072B2", "s", "-"),
        ("calibrated_L0_20", "$L_0$=20", "#6A3D9A", "^", "-"),
    ]
    for key, lab, col, mk, ls in regimes:
        ys = [sweep[key]["pairs"][p]["median_sres"] for p in PAIRS]
        ax.plot(x, ys, color=col, marker=mk, ls=ls, lw=1.5, ms=4.0, zorder=3, label=lab)
    ax.axhline(t_med, color=AMBER, ls="--", lw=1.5, zorder=2, label="T-SAE")
    ax.set_xticks(x)
    ax.set_xticklabels(["0→1", "1→2", "2→3", "3→4"], fontsize=6.4)
    ax.set_xlabel("MSAE block pair", labelpad=1)
    ax.set_ylabel("Median $S_{\\mathrm{res}}$", labelpad=1)
    ax.set_ylim(-0.01, 0.39)
    ax.set_title("(d) Threshold $L_0$ sweep", fontweight="bold", pad=3)
    ax.legend(loc="upper left", ncol=2, fontsize=5.6, frameon=True, framealpha=0.92,
              columnspacing=0.45, handlelength=1.1, handletextpad=0.25, borderpad=0.2)
    ax.grid(color=GRID, lw=0.6, zorder=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    out.mkdir(parents=True, exist_ok=True)
    path = out / "gemma_single_col.png"
    fig.savefig(path, dpi=350, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    return path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--stats-root", type=Path, default=C.OUT_DIR,
                    help="folder holding stage-01 .pt statistics, laid out like outputs/")
    ap.add_argument("--out", type=Path, default=PAPER_DIR)
    args = ap.parse_args()
    print("wrote", write_pcfg_single_col(args.stats_root, args.out))
    print("wrote", write_gemma_single_col(args.stats_root, args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
