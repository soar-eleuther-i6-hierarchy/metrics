"""
PCFG formatting sweep, depth of the PCFG Matryoshka blocks, and the two gemma-2-2b B0 hubs.

    python3 -m reporting.make_pcfg_confounds [--stats-root DIR] [--out DIR]

Output: pcfg_and_confounds_compact.png under outputs/paper_figuers/ (or --out).

    (a) the 12 PCFG runs (4 delimiter densities x 3 seeds), block pair B0 -> B1: share of
        candidate edges that are frequency-driven (rare-token survival < 0.5), and share of
        probe-scored edges passing the probe rank check. Mean and standard deviation over seeds.
    (b) candidate edges summed over the 12 runs for each adjacent block pair (bars, log scale),
        and the share of child-block latents that never fire on the graded tokens, averaged
        over the runs (line, right axis).
    (c) firing rate of Matryoshka gemma-2-2b L12 latents #44 and #114 at three position ranges
        of 1,024-token documents, on code, and on the five non-English Wikipedias.

Reads
    outputs/pcfg-matryoshka/fmt_*/metrics_report.json and second_pass.json
    outputs/gemma-2-2b/layer_12/superparents_44_114_domains_positions.json
        (validation/check_superparents_domains_positions.py)
    pcfg-matryoshka/fmt_*/exp0_stats.pt under --stats-root, for the dead-latent line in (b)
        (gitignored, on the Hub; without it the line is left out)
"""

from __future__ import annotations

import argparse
import statistics
from pathlib import Path

import numpy as np

import config as C
from reporting.make_metric_ridges import GRID, INK, PAPER_DIR, load_json, load_stats, style
from run_metrics import block_selector

PCFG = C.OUT_DIR / "pcfg-matryoshka"
HUBS = C.OUT_DIR / "gemma-2-2b" / "layer_12" / "superparents_44_114_domains_positions.json"
DENSITY = {"0000": "0.00", "1667": "0.17", "2308": "0.23", "2400": "0.24"}   # share of delimiter tokens
NON_EN = ["Arabic Wikipedia", "French Wikipedia", "Spanish Wikipedia", "German Wikipedia", "Chinese Wikipedia"]
ORANGE, BLUE, PINK, RED = "#D55E00", "#0072B2", "#CC79A7", "#C0392B"


def sweep_by_density() -> dict:
    """{density: {"freq": [% per seed], "probe": [% per seed]}} on B0 -> B1."""
    out: dict = {}
    for d in sorted(PCFG.glob("fmt_*")):
        rep = load_json(d / "metrics_report.json")
        p = next(q for q in rep["pairs"] if q["pair"] == "0->1")
        sp = load_json(d / "second_pass.json")["0->1"]["sres"]
        e = out.setdefault(DENSITY[d.name.split("_")[1]], {"freq": [], "probe": []})
        e["freq"].append(100 * p["freq_control"]["frac_freq_driven"])
        e["probe"].append(100 * sp["frac_pass"])
    return out


def candidates_by_pair() -> dict:
    """{pair: candidate edges summed over the 12 runs}."""
    tot: dict = {}
    for d in sorted(PCFG.glob("fmt_*")):
        for q in load_json(d / "metrics_report.json")["pairs"]:
            tot[q["pair"]] = tot.get(q["pair"], 0) + q["n_candidate_edges"]
    return tot


def dead_by_child_block(stats_root: Path) -> dict | None:
    """{child block: mean % of its latents with zero firings}, or None without the statistics."""
    paths = sorted((stats_root / "pcfg-matryoshka").glob("fmt_*/exp0_stats.pt"))
    if not paths:
        print(f"note: no PCFG statistics under {stats_root}, panel (b) has no dead-latent line")
        return None
    per_run = []
    for p in paths:
        st = load_stats(p)
        sel, fire = block_selector(st), st["fire_count"]
        n_blocks = len(st["config"]["block_ranges"])
        per_run.append({b: 100 * float((fire[sel(b)] == 0).float().mean()) for b in range(1, n_blocks)})
    return {b: statistics.mean(r[b] for r in per_run) for b in per_run[0]}


def hub_rates() -> tuple[list, list, list]:
    d = load_json(HUBS)
    pos = d["_L0_by_position_long_docs"]
    keys = list(pos)[:3]                                   # 1-127, 128-511, 512-1023
    labels = ["Pos.\n1–127", "Pos.\n128–511", "Pos.\n512–1K", "Code\n(1–127)", "Non-EN\n(1–127)"]
    r44 = [pos[k]["rate_44"] for k in keys] + [d["Code (Github)"]["rate_44"],
                                               statistics.mean(d[k]["rate_44"] for k in NON_EN)]
    r114 = [pos[k]["rate_114"] for k in keys] + [d["Code (Github)"]["rate_114"],
                                                 statistics.mean(d[k]["rate_114"] for k in NON_EN)]
    return labels, [100 * v for v in r44], [100 * v for v in r114]


def _clean(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)


def write_figure(sweep, cands, dead, hubs, out: Path) -> Path:
    plt = style()
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.6), gridspec_kw={"wspace": 0.5})

    ax = axes[0]
    dens = sorted(sweep)
    x = np.arange(len(dens))
    for key, col, mk, lab, dx in (("freq", ORANGE, "o", "Frequency-driven (%)", -0.06),
                                  ("probe", BLUE, "s", "Probe $S_{\\mathrm{res}}$ pass (%)", 0.06)):
        m = [statistics.mean(sweep[d][key]) for d in dens]
        sd = [statistics.stdev(sweep[d][key]) for d in dens]
        ax.errorbar(x + dx, m, yerr=sd, color=col, marker=mk, ms=6, lw=2, capsize=3, label=lab, zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels(dens)
    ax.set_xlabel("PCFG delimiter density")
    ax.set_ylabel("% of B0→B1 candidates")
    ax.set_ylim(-2, 31)
    ax.legend(frameon=False, loc="upper left", fontsize=8)
    ax.set_title("(a) PCFG formatting sweep (3 seeds/density)", fontweight="bold", fontsize=10)
    _clean(ax)

    ax = axes[1]
    pairs = sorted(cands, key=lambda p: int(p.split("->")[0]))
    xb = np.arange(len(pairs))
    vals = [cands[p] for p in pairs]
    bars = ax.bar(xb, vals, 0.58, color=BLUE, alpha=0.85, zorder=2, label="Candidates")
    for xi, v in zip(xb, vals):
        if 20 <= v < max(vals):     # mid-height bars: label inside, clear of the dead-latent line
            ax.text(xi, v / 1.6, f"{v}", ha="center", va="center", fontsize=8, fontweight="bold", color="white")
        else:
            ax.text(xi, v * 1.25, f"{v}", ha="center", va="bottom", fontsize=8, fontweight="bold", color=INK)
    ax.set_yscale("log")
    ax.set_ylim(0.8, max(vals) * 4)
    ax.set_xticks(xb)
    ax.set_xticklabels([p.replace("->", "→") for p in pairs], fontsize=8)
    ax.set_xlabel("PCFG adjacent block pair")
    ax.set_ylabel("Summed candidates (log)")
    ax.set_title("(b) Deeper PCFG blocks rarely fire", fontweight="bold", fontsize=10)
    _clean(ax)
    handles = [bars]
    if dead:
        ax2 = ax.twinx()
        ys = [dead[int(p.split("->")[1])] for p in pairs]
        (ln,) = ax2.plot(xb, ys, color=RED, ls="--", marker="o", lw=2, ms=6, label="Dead % (right)")
        ax2.set_ylim(0, 88)
        ax2.set_yticks([0, 20, 40, 60, 80])
        ax2.set_ylabel("Dead latents in child block (%)", color=RED)
        ax2.tick_params(axis="y", colors=RED)
        for s in ("top", "left"):
            ax2.spines[s].set_visible(False)
        handles.append(ln)
    ax.legend(handles=handles, frameon=False, loc="upper right", fontsize=8)

    ax = axes[2]
    labels, r44, r114 = hubs
    xh = np.arange(len(labels))
    w = 0.36
    ax.bar(xh - w / 2, r44, w, color=BLUE, zorder=2, label="Feat. #44 (dense)")
    ax.bar(xh + w / 2, r114, w, color=PINK, zorder=2, label="Feat. #114 (doc-start)")
    ax.set_xticks(xh)
    ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_ylim(0, 118)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Firing rate (% of tokens)")
    ax.legend(frameon=False, loc="upper center", ncol=2, fontsize=8, bbox_to_anchor=(0.5, 1.02))
    ax.set_title("(c) Dense (#44) vs. position (#114)", fontweight="bold", fontsize=10)
    _clean(ax)

    out.mkdir(parents=True, exist_ok=True)
    path = out / "pcfg_and_confounds_compact.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--stats-root", type=Path, default=C.OUT_DIR,
                    help="folder holding the stage-01 statistics, laid out like outputs/")
    ap.add_argument("--out", type=Path, default=PAPER_DIR)
    a = ap.parse_args()
    sweep, cands, dead, hubs = sweep_by_density(), candidates_by_pair(), dead_by_child_block(a.stats_root), hub_rates()
    for d, v in sorted(sweep.items()):
        print(d, {k: (round(statistics.mean(x), 1), round(statistics.stdev(x), 1)) for k, x in v.items()})
    print("candidates", cands)
    print("dead %", {k: round(v, 1) for k, v in (dead or {}).items()})
    print("hubs", [(l.replace("\n", " "), round(a_, 1), round(b_, 1)) for l, a_, b_ in zip(*hubs)])
    print("wrote", write_figure(sweep, cands, dead, hubs, a.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
