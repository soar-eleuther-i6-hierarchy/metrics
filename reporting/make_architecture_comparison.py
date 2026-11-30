"""
Matryoshka against T-SAE on gemma-2-2b L12: how each edge metric moves with the parent's
firing rate, and what changes when the Matryoshka SAE is run at a lower L0.

    python3 -m reporting.make_architecture_comparison [--stats-root DIR] [--out DIR]

Output: gemma_blocks_architecture_comparison.png under outputs/paper_figuers/ (or --out).

    (a) coverage R against parent firing rate on all supported B0 -> B1 pairs, both SAEs, with
        the Matryoshka toy's true edges and non-edges, and the chance line R = P(p)
    (b) PMI against parent firing rate on candidate edges, per block pair, with the ceiling -ln P(p)
    (c) probe S_res against parent firing rate on probe-scored edges, per block pair
    (d) median probe S_res per Matryoshka block pair at L0 = 90.6, 40 and 20, with the T-SAE

Reads
    exp0_stats.pt of gemma-2-2b/layer_12 and gemma-2-2b-tsae/layer_12, and the Matryoshka toy's
        toy_stats.pt, under --stats-root (gitignored, on the Hub)
    outputs/gemma-2-2b/layer_12/second_pass.json, outputs/gemma-2-2b-tsae/layer_12/second_pass.json
    outputs/toy-temporal/toy_probe/matryoshka_toy.json
    outputs/gemma-2-2b/layer_12/sparsity_sweep_l0_91_40_20.json
    outputs/gemma-2-2b/layer_12/sparsity_sweep_per_edge.json for block pair B3 -> B4, which
    the stage-01 statistics do not hold (released threshold, L0 = 90.6)
"""

from __future__ import annotations

import argparse
import statistics
from pathlib import Path

import numpy as np

import config as C
from reporting.make_metric_ridges import GRID, INK, PAPER_DIR, edge_frame, load_json, load_stats, sres_edges, style

G12 = C.OUT_DIR / "gemma-2-2b" / "layer_12"
T12 = C.OUT_DIR / "gemma-2-2b-tsae" / "layer_12"
SWEEP = G12 / "sparsity_sweep_l0_91_40_20.json"
PER_EDGE = G12 / "sparsity_sweep_per_edge.json"
TOY_PROBE = C.OUT_DIR / "toy-temporal" / "toy_probe" / "matryoshka_toy.json"
PAIRS = ["0->1", "1->2", "2->3", "3->4"]
PAIR_COL = {"0->1": "#0072B2", "1->2": "#009E73", "2->3": "#CC79A7", "3->4": "#6A3D9A"}
ORANGE, GREEN, GREY, LIGHT = "#E69F00", "#009E73", "#8A94A6", "#7FB2DA"


def _arrow(p: str) -> str:
    return "B{}→B{}".format(*p.split("->"))


def _rates(stats) -> np.ndarray:
    return (stats["fire_count"].double() / int(stats["total_tokens"])).numpy()


def _candidate_points(stats, key):
    f = edge_frame(stats, key)
    m = f["cand"]
    return f["parent_rate"][m].numpy(), f["pmi"][m].numpy()


def _sres_points(stats, second_pass: Path, key):
    rate = _rates(stats)
    e = sres_edges(second_pass, key)
    return np.array([rate[x["parent"]] for x in e]), np.array([x["s_res"] for x in e])


def collect(root: Path) -> dict:
    d: dict = {"pmi": {}, "sres": {}}
    st = load_stats(root / "gemma-2-2b/layer_12/exp0_stats.pt")
    f = edge_frame(st, "0->1")
    d["cov_msae"] = (f["parent_rate"][f["supported"]].numpy(), f["R"][f["supported"]].numpy())
    sp = load_json(G12 / "second_pass.json")
    for k in [p for p in PAIRS if p in st["cofire"]]:
        d["pmi"][f"MSAE {_arrow(k)}"] = (_candidate_points(st, k), PAIR_COL[k])
        if k in sp:
            d["sres"][f"MSAE {_arrow(k)}"] = (_sres_points(st, G12 / "second_pass.json", k), PAIR_COL[k])
    del st
    # B3->B4 is not in the stage-01 statistics; its per-edge values come from the
    # sparsity sweep at the released threshold (validation/sparsity_sweep_gemma_l12.py)
    pe = load_json(PER_EDGE) if PER_EDGE.exists() else None
    if pe:
        e = pe["jumprelu_L0_91"]["3->4"]
        cand = e["candidates"]
        rate_of = dict(zip(cand["parent"], cand["parent_rate"]))
        d["pmi"]["MSAE B3→B4"] = ((np.array(cand["parent_rate"]), np.array(cand["pmi"])), PAIR_COL["3->4"])
        d["sres"]["MSAE B3→B4"] = ((np.array([rate_of[x["parent"]] for x in e["scored"]]),
                                    np.array([x["s_res"] for x in e["scored"]])), PAIR_COL["3->4"])
    else:
        print(f"note: {PER_EDGE} not found; (b) and (c) show B0->B1 to B2->B3")

    st = load_stats(root / "gemma-2-2b-tsae/layer_12/exp0_stats.pt")
    f = edge_frame(st, "0->1")
    d["cov_tsae"] = (f["parent_rate"][f["supported"]].numpy(), f["R"][f["supported"]].numpy())
    d["pmi"]["T-SAE B0→B1"] = (_candidate_points(st, "0->1"), ORANGE)
    d["sres"]["T-SAE B0→B1"] = (_sres_points(st, T12 / "second_pass.json", "0->1"), ORANGE)
    d["tsae_n_cand"] = int(f["cand"].sum())
    del st

    toy = load_stats(root / "toy-temporal/pipeline/matryoshka_toy/toy_stats.pt")
    rate = _rates(toy)
    pairs = load_json(TOY_PROBE)["pairs"]
    d["toy_true"] = [(rate[p["parent"]], p["R"]) for p in pairs if p["true_edge"]]
    d["toy_non"] = [(rate[p["parent"]], p["R"]) for p in pairs if not p["true_edge"]]
    d["sweep"] = load_json(SWEEP)
    return d


def _log_x(ax):
    ax.set_xscale("log")
    ax.set_xlim(3e-4, 1.35)
    ax.set_xlabel("Parent firing rate $P(p)$")


def _clean(ax):
    ax.grid(color=GRID, lw=0.8, zorder=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def write_figure(d: dict, out: Path) -> Path:
    plt = style()
    fig, axes = plt.subplots(2, 2, figsize=(9.07, 5.64))
    xs = np.logspace(np.log10(3e-4), 0, 200)

    ax = axes[0, 0]
    ax.scatter(*d["cov_msae"], s=5, color=PAIR_COL["0->1"], alpha=0.25, lw=0, label="MSAE B0→B1", zorder=2)
    ax.scatter(*d["cov_tsae"], s=5, color=ORANGE, alpha=0.25, lw=0, label="T-SAE B0→B1", zorder=2)
    ax.scatter(*zip(*d["toy_non"]), s=45, color=GREY, edgecolor="white", lw=0.6, label="Toy non-edges", zorder=4)
    ax.scatter(*zip(*d["toy_true"]), s=45, color=GREEN, edgecolor="white", lw=0.6, label="Toy true edges", zorder=4)
    ax.plot(xs, xs, color=INK, lw=1.3, label="Chance $R = P(p)$", zorder=3)
    ax.axhline(C.EDGE_TAU, color="#555B66", ls=":", lw=1, zorder=1)
    ax.annotate("Hubs #44, #114", xy=(0.97, 0.98), xytext=(0.035, 0.85), fontsize=9, fontweight="bold",
                color=INK, arrowprops=dict(arrowstyle="->", color=INK, lw=1))
    _log_x(ax)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Reverse coverage $R = P(p\\mid c)$")
    ax.set_title("(a) Coverage follows parent base rate on B0→B1", fontweight="bold", fontsize=10)
    ax.legend(loc="upper left", fontsize=7.5, markerscale=1.0, framealpha=0.9)
    _clean(ax)

    ax = axes[0, 1]
    ax.plot(xs, -np.log(xs), color=INK, lw=1.3, label="Ceiling $-\\ln P(p)$", zorder=3)
    for lab, ((x, y), col) in d["pmi"].items():
        ax.scatter(x, y, s=8, color=col, alpha=0.35, lw=0, label=lab, zorder=2)
    _log_x(ax)
    ax.set_ylabel("PMI (nats)")
    ax.set_title("(b) PMI gap vanishes at matched parent rate", fontweight="bold", fontsize=10)
    ax.legend(loc="lower left", fontsize=7.5, markerscale=2.2, framealpha=0.9)
    _clean(ax)

    ax = axes[1, 0]
    for lab, ((x, y), col) in d["sres"].items():
        ax.scatter(x, y, s=8, color=col, alpha=0.35, lw=0, zorder=2 if lab.startswith("MSAE") else 3)
    t_med = statistics.median(d["sres"]["T-SAE B0→B1"][0][1])
    ax.annotate(f"T-SAE B0→B1\n(median {t_med:.3f})", xy=(0.011, 0.37), xytext=(0.045, 0.55), fontsize=8.5,
                fontweight="bold", color="#A86A00", arrowprops=dict(arrowstyle="->", color="#A86A00", lw=1))
    hi = d["sweep"]["jumprelu_L0_91"]["pairs"]
    m23, m34 = hi["2->3"]["median_sres"], hi["3->4"]["median_sres"]
    lo_m, hi_m = min(m23, m34), max(m23, m34)
    ax.annotate(f"Released MSAE B2→B4\n(median {lo_m:.3f}–{hi_m:.3f})", xy=(0.009, 0.03), xytext=(0.04, -0.11),
                fontsize=8.5, fontweight="bold", color=PAIR_COL["3->4"],
                arrowprops=dict(arrowstyle="->", color=PAIR_COL["3->4"], lw=1))
    _log_x(ax)
    ax.set_ylabel("Continuous probe $S_{\\mathrm{res}}$")
    ax.set_title("(c) Probe gap persists at matched ~1% rate", fontweight="bold", fontsize=10)
    _clean(ax)

    ax = axes[1, 1]
    sw = d["sweep"]
    x = np.arange(len(PAIRS))
    regimes = [("jumprelu_L0_91", "MSAE exported", LIGHT, "o", "--"),
               ("calibrated_L0_40", "MSAE target", "#0072B2", "s", "-"),
               ("calibrated_L0_20", "MSAE matched", "#6A3D9A", "^", "-")]
    for key, lab, col, mk, ls in regimes:
        ys = [sw[key]["pairs"][p]["median_sres"] for p in PAIRS]
        ax.plot(x, ys, color=col, marker=mk, ls=ls, lw=2.2, ms=7, zorder=3,
                label=f"{lab} ($L_0 = {sw[key]['L0']:.1f}$)")
    for xi, p in zip(x, PAIRS):
        r = sw["calibrated_L0_20"]["pairs"][p]
        ax.annotate(f"n={r['n_cand']}", (xi, r["median_sres"]), xytext=(0, -14 if xi else 12),
                    textcoords="offset points", ha="center", fontsize=8, fontweight="bold", color="#6A3D9A")
    ax.axhline(t_med, color=ORANGE, ls="--", lw=2.2, zorder=2,
               label="T-SAE B0→B1 ($L_0 = 20.0, n = {}$)".format(f"{d['tsae_n_cand']:,}".replace(",", "{,}")))
    ax.set_xticks(x)
    ax.set_xticklabels([_arrow(p) for p in PAIRS])
    ax.set_xlabel("Matryoshka block pair")
    ax.set_ylabel("Median continuous $S_{\\mathrm{res}}$")
    ax.set_ylim(-0.01, 0.43)
    ax.set_title("(d) Sparsity sweep ($L_0 = 90.6 \\to 40.0 \\to 20.0$)", fontweight="bold", fontsize=10)
    ax.legend(loc="upper center", ncol=2, fontsize=7, framealpha=0.95, bbox_to_anchor=(0.5, 1.0))
    _clean(ax)

    fig.tight_layout(h_pad=1.2, w_pad=1.5)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "gemma_blocks_architecture_comparison.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--stats-root", type=Path, default=C.OUT_DIR,
                    help="folder holding the stage-01 statistics, laid out like outputs/")
    ap.add_argument("--out", type=Path, default=PAPER_DIR)
    a = ap.parse_args()
    d = collect(a.stats_root)
    print("supported pairs: MSAE", len(d["cov_msae"][0]), "T-SAE", len(d["cov_tsae"][0]))
    print("candidates:", {k: len(v[0][0]) for k, v in d["pmi"].items()})
    print("probe-scored:", {k: (len(v[0][1]), round(statistics.median(v[0][1]), 3)) for k, v in d["sres"].items()})
    print("wrote", write_figure(d, a.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
