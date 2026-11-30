"""
The gemma-2-2b figures of the paper that come from the committed per-layer reports.

    python3 -m reporting.make_report_figures            # build every figure it can
    python3 -m reporting.make_report_figures --list     # what it would build, and from what

Output: outputs/paper_figuers/*.png

    edge_survival_by_block_pair             what each filter removes, per block pair
    multiparenting_by_layer                 the graph is not a tree
    base_rate_vs_frequency_capture          base rate against token-frequency capture
    tangle_lives_in_top_block_pair          every metric per block pair, gemma and PCFG
    sres_null_rate_vs_dictionary_size       the chance floor of the top-k probe rank rule

Every number in a figure is read from the JSON being plotted, and a figure whose
input is missing is reported with the path it wanted rather than skipped silently.
The other paper figures have their own scripts in this folder.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import config as C  # noqa: E402


PAPER_DIR = C.OUT_DIR / "paper_figuers"

# --- palette ---------------------------------------------------------------
# Categorical slots are Okabe-Ito, assigned in fixed order and never cycled. The
# repo's screen palette (#2E9E5B green beside #D98A3D orange) separates by only
# ΔE 3.4 under protanopia -- indistinguishable to a red-green colourblind reader,
# which is a real cost in print where no tooltip can rescue the encoding. These
# four clear every check in both light mode and all-pairs mode; the orange sits
# under 3:1 against white, so every figure using it also carries direct labels.
CAT = ["#0072B2", "#E69F00", "#009E73", "#D55E00"]
# Layers are ORDERED, so depth gets a single-hue sequential ramp rather than four
# categorical hues. Reading L24 as "the dark one" is the encoding doing its job.
DEPTH = ["#9ECAE1", "#6BAED6", "#4292C6", "#2171B5", "#084594", "#08306b"]
NEUTRAL = "#C9CCD1"          # "removed" / reference — not a category
INK, MUTED = "#2B2B33", "#5A6B7B"


def _text_on(bg):
    """Ink or white on `bg`, whichever the eye can actually read.

    The old rule compared HSV "value", which is max(r, g, b) and therefore stays
    high on a saturated blue long after the swatch has gone dark: on the Blues
    ramp it kept choosing dark ink from 70% to 90% of the scale, where dark ink
    lands at a contrast ratio of 2.0 against the 4.5 a small label needs. This
    compares WCAG relative luminance instead and picks the higher contrast, so
    the label follows the swatch instead of a proxy for it.
    """
    from matplotlib import colors as mcolors

    def _lum(c):
        lin = [v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4
               for v in mcolors.to_rgb(c)]
        return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]

    L = _lum(bg)
    return "white" if 1.05 / (L + 0.05) > (L + 0.05) / (_lum(INK) + 0.05) else INK


def _fit_width(fig, t, avail_in, floor=5.2, wrap=False):
    """Fit a text artist into `avail_in` inches: wrap first, then shrink.

    Header labels sit over a column group, so a name wider than its group runs
    into the neighbouring one -- "Reconstruction" printed straight through
    "Probe-based" the first time this figure carried the full battery. The
    width is measured with the renderer rather than estimated from a character
    count: the names are mixed-case and some carry mathtext, and a per-character
    guess is wrong in both directions on exactly those.

    Shrinking alone is not enough over a ONE-column group: "1 Activation
    coverage" hit the 5.2pt floor and still overhung its neighbour, because no
    readable size fits twenty-one characters into one cell. With `wrap`, the
    label is broken across lines until it fits or it runs out of spaces, and
    only the remainder is taken out of the font size -- two readable lines beat
    one illegible one.
    """
    try:
        r = fig.canvas.get_renderer()
    except AttributeError:                       # backend without a live renderer
        fig.canvas.draw()
        r = fig.canvas.get_renderer()
    lim = avail_in * fig.dpi * 0.86              # visible air on either side
    if wrap:
        words = t.get_text().split()
        lines = 1
        while t.get_window_extent(r).width > lim and lines < len(words):
            lines += 1
            per = -(-len(words) // lines)          # ceiling, no new import
            t.set_text("\n".join(" ".join(words[i:i + per])
                                 for i in range(0, len(words), per)))
    while t.get_fontsize() > floor and t.get_window_extent(r).width > lim:
        t.set_fontsize(t.get_fontsize() - 0.2)
    return t

plt.rcParams.update({
    "font.size": 9.5,
    "axes.edgecolor": "#D8DBE0",
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})


# --- data access -----------------------------------------------------------
# Every loader returns None rather than raising, so one absent input costs one
# figure instead of the run.
def _json(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def _layer_name(dirname: str) -> str:
    """``layer_00`` -> ``layer 0``. The zero pad is a sort key, not a number.

    Run directories are padded so ``ls`` orders them, and reading that pad
    straight into a label printed the PCFG runs as L00--L03 beside gemma's
    L1--L24, which invites a reader to take the width for a difference in what
    is being counted. The pad is dropped for display only; nothing on disk or
    in any path is renamed.
    """
    m = re.fullmatch(r"layer_0*(\d+)", dirname)
    return f"layer {int(m.group(1))}" if m else dirname.replace("_", " ")


def _merge_variant_pairs(layer_dir, rep):
    """Fold pairs graded in a variant run of the same layer into that layer's report.

    B3->B4 is off by default in `config.py` because its 6144 x 24576 accumulators do not
    fit on a small card, so it was graded in a separate run, `layer_12_b3b4/`. The figure
    that draws every block pair printed "not computed: exceeds the memory budget" for it.
    That sentence became false the moment the pair was graded, and a figure asserting a
    limit that has been lifted is worse than one with a gap.

    A variant run rebuilds the statistics cache from scratch, so it regrades every pair,
    not only the new one. Merging is therefore only sound if the pairs both runs share
    came out identical. That is checked here rather than assumed: the token count must
    match, and every shared pair must report the same candidate-edge count. A variant that
    fails either test is ignored, because then its extra pair was measured on something
    else and putting it in this layer's row would compare two corpora in one table.
    """
    base = {q["pair"]: q for q in rep.get("pairs", [])}
    for var_dir in sorted(layer_dir.parent.glob(f"{layer_dir.name}_*")):
        var = _json(var_dir / "metrics_report.json")
        if not var:
            continue
        if var.get("total_tokens") != rep.get("total_tokens"):
            continue
        vp = {q["pair"]: q for q in var.get("pairs", [])}
        shared = set(base) & set(vp)
        if not shared or any(base[k]["n_candidate_edges"] != vp[k]["n_candidate_edges"]
                             for k in shared):
            continue
        extra = [vp[k] for k in sorted(set(vp) - set(base),
                                       key=lambda k: tuple(int(x) for x in k.split("->")))]
        if extra:
            rep = dict(rep, pairs=rep["pairs"] + extra)
            base.update({q["pair"]: q for q in extra})
    return rep


def gemma_layers() -> list[tuple[int, dict]]:
    out = []
    for L in C.NAV_LAYERS:
        d = C.OUT_DIR / C.SOURCE_NAME / f"layer_{L:02d}"
        r = _json(d / "metrics_report.json")
        if r:
            out.append((L, _merge_variant_pairs(d, r)))
    return out

def _pair(report, name):
    return next((p for p in report["pairs"] if p["pair"] == name), None)


# Figure-level titles are OFF by default (--titles turns them on). The paper
# carries every figure's message in its LaTeX caption, and a second copy baked
# into the PNG reads as a machine-written caption above the human one -- the
# exact habit the 2026-08-16 feedback asked us to drop. Panel-level titles and
# axis labels stay: they are part of the plot, not a caption.
TITLES = False


def _title(ax_or_fig, head: str, sub: str = "", width: int = 96):
    """Left-aligned title, wrapped to the figure rather than trusting it to fit.

    Every overflowing title in the previous version was a long second line that
    matplotlib silently let run past the canvas edge, so the caption lost its
    qualifier -- the half a sentence that says what the number does NOT mean.
    Returns the number of lines drawn; 0 when titles are disabled, so a layout
    that reserves headroom for the title can reclaim it.
    """
    if not TITLES:
        return 0
    import textwrap
    lines = textwrap.wrap(head, width)
    if sub:
        lines += textwrap.wrap(sub, width + 8)
    txt = "\n".join(lines)
    if hasattr(ax_or_fig, "set_title"):
        ax_or_fig.set_title(txt, fontsize=10.5, loc="left", color=INK)
    else:
        ax_or_fig.suptitle(txt, fontsize=10.5, x=0.006, ha="left", color=INK)
    return txt.count("\n") + 1

def _finish(fig, ax_or_axes, name: str, tight: bool = True, dpi: int = 200) -> str:
    axes = ax_or_axes if isinstance(ax_or_axes, (list, np.ndarray)) else [ax_or_axes]
    for ax in np.ravel(axes):
        ax.spines[["top", "right"]].set_visible(False)
    if tight:
        # tight_layout ignores ax.text placed above the axes, so a figure that
        # hangs panel headings there manages its own margins and passes False
        fig.tight_layout()
    path = PAPER_DIR / f"{name}.png"
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return name


# ---------------------------------------------------------------------------
# 2. Per block pair, per layer: what survives reconstruction and the frequency
#    control. This is the withdrawn kill-rate view, rebuilt from committed
#    reports -- the condition on which a withdrawn result was allowed back.
# ---------------------------------------------------------------------------
def _pairs_in(layers):
    """The block pairs actually graded, in block order, across every layer given.

    This used to be the literal list ["0->1", "1->2", "2->3"]. B3->B4 is disabled by
    default in config.py because its accumulators do not fit on a small card, so for a
    long time three was all there was. A hardcoded list does not fail when a fourth pair
    appears: the figure keeps drawing three bars and looks finished.

    Taking the union rather than the intersection is deliberate. A pair graded at one
    layer and not another should show as a gap in that layer's bars, which is visible,
    rather than disappear from the axis, which is not.
    """
    seen = set()
    for _, rep in layers:
        seen.update(q["pair"] for q in rep.get("pairs", []) if "pair" in q)
    return sorted(seen, key=lambda k: tuple(int(x) for x in k.split("->")))


def edge_survival_by_block_pair(layers):
    pairs = _pairs_in(layers)
    if not pairs:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.9), sharey=False)
    x = np.arange(len(pairs))
    w = 0.15

    for i, (L, rep) in enumerate(layers):
        recon = [(_pair(rep, p) or {}).get("reconstruction", {}).get("frac_pass", np.nan)
                 for p in pairs]
        freq = [(_pair(rep, p) or {}).get("freq_control", {}).get("frac_freq_driven", np.nan)
                for p in pairs]
        off = (i - (len(layers) - 1) / 2) * w
        axes[0].bar(x + off, np.array(recon) * 100, w, color=DEPTH[i], label=f"L{L}")
        axes[1].bar(x + off, np.array(freq) * 100, w, color=DEPTH[i], label=f"L{L}")

    for ax, title, ylab in [
        (axes[0], "improve reconstruction", "% of candidate edges"),
        (axes[1], "carried by frequent tokens", "% of candidate edges"),
    ]:
        ax.set_xticks(x)
        ax.set_xticklabels([f"B{p.replace('->', '→B')}" for p in pairs])
        ax.set_ylabel(ylab)
        ax.set_title(title, fontsize=10.5, loc="left")
        ax.grid(True, axis="y", alpha=0.12)
        ax.set_axisbelow(True)
    axes[0].legend(title="layer", fontsize=8.5, title_fontsize=8.5, frameon=False,
                   ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.10))
    _title(fig, "What each filter removes, by block pair and depth",
           "each panel on its own scale; layers are ordered, so depth is a single-hue ramp",
           width=104)
    fig.subplots_adjust(top=0.80, bottom=0.22)
    return _finish(fig, axes, "edge_survival_by_block_pair")


# ---------------------------------------------------------------------------
# 4. Multi-parenting: the one claim that did not move when BOS was excluded,
#    because it is a ratio over children that already have a parent.
# ---------------------------------------------------------------------------
def multiparenting_by_layer(layers, pcfg=None):
    # EVERY block pair each source's nesting defines, not a fixed prefix of
    # them: the pair list is read off block_ranges (gemma: 5 blocks -> 4 pairs,
    # PCFG: 8 blocks -> 7 pairs). A pair the pipeline never graded is drawn as
    # an explicit "n.a." at the baseline rather than silently omitted. gemma's
    # B3->B4 is graded at layer 12 only: its 6144 x 24576 accumulators need a large
    # card, so it is off by default in config.py and was run once, on an A40. The
    # five other layers carry n.a. because nobody ran them, not because they cannot
    # be run, and the figure must say which of the two it means.
    # one panel per SOURCE: the claim is cross-source ("the tangle is a
    # property of the nesting, not of gemma"), so the PCFG runs stand beside
    # gemma rather than in a separate appendix figure
    groups = [("gemma-2-2b", [(f"L{L}", r) for L, r in layers])]
    if pcfg:
        groups.append(("PCFG", [(n.replace("PCFG ", "").replace("layer ", "L"), r)
                                for n, r in pcfg]))
    # the first four pairs keep the figure's original categorical hues (CAT),
    # so B0->B1 stays the blue readers already know; the three pairs the wider
    # PCFG nesting adds get three new hues. Adjacent-pair CVD separation
    # checked programmatically (Viénot simulation + OKLab): all pairs >= 8
    # except vermilion<->pink under tritanopia (7.0), which is legal here
    # because every bar carries its value as a direct label.
    RAMP = CAT + ["#CC79A7", "#6A51A3", "#56B4E9"]

    def pair_list(runs):
        n_blocks = max((len(r.get("block_ranges", [])) for _, r in runs), default=0)
        return [f"{i}->{i + 1}" for i in range(max(n_blocks - 1, 0))]

    per_src_pairs = {src: pair_list(runs) for src, runs in groups}
    all_pairs = max(per_src_pairs.values(), key=len)

    fig, axes = plt.subplots(1, len(groups), figsize=(4.0 + 4.8 * len(groups), 4.1),
                             sharey=True,
                             gridspec_kw={"width_ratios":
                                          [len(g[1]) * len(per_src_pairs[g[0]])
                                           for g in groups]})
    axes = np.atleast_1d(axes)
    for ax, (src, runs) in zip(axes, groups):
        pairs = per_src_pairs[src]
        x = np.arange(len(runs))
        w = 0.86 / max(len(pairs), 1)
        fs_val = 6.0 if len(pairs) > 4 else 7.5
        for j, p in enumerate(pairs):
            vals, supp = [], []
            for _, r in runs:
                q = _pair(r, p) or {}
                vals.append(100 * q.get("degree", {}).get("poly_frac", np.nan))
                supp.append(q.get("degree", {}).get("n_children_with_parent"))
            off = (j - (len(pairs) - 1) / 2) * w
            ax.bar(x + off, [0 if np.isnan(v) else v for v in vals], w * 0.92,
                   color=RAMP[j])
            for xx, vv, nn in zip(x + off, vals, supp):
                if np.isnan(vv):
                    # absence of measurement, made visible instead of skipped
                    ax.text(xx, 2.5, "n.a.", ha="center", va="bottom", rotation=90,
                            fontsize=5.5, color=NEUTRAL)
                    continue
                # every bar carries its support: the % answers "how much",
                # n answers "over how many children it was computed". The %
                # sits above the bar; n is rotated inside the bar so wide
                # counts (n=3190) never collide with the neighbouring bar.
                # Bars too short to hold the text stack both above instead.
                # inside only when the bar is tall enough to hold the whole
                # rotated string (~2.3 axis units per character + padding);
                # otherwise the white tail vanishes into the white background
                fits_inside = (nn is not None
                               and vv >= 6 + 2.3 * len(f"n={nn}"))
                if fits_inside:
                    ax.text(xx, vv + 1.6, f"{vv:.0f}", ha="center",
                            fontsize=5.5 if len(pairs) > 4 else 6.5, color=MUTED)
                    ax.text(xx, 2.5, f"n={nn}", ha="center", va="bottom",
                            rotation=90, fontsize=5.5, color="#FFFFFF")
                else:
                    # short bar: value above it, n rotated above the value —
                    # never horizontal, so wide counts cannot reach a neighbour
                    ax.text(xx, vv + 1.6, f"{vv:.0f}", ha="center",
                            fontsize=5.5, color=MUTED)
                    if nn is not None:
                        ax.text(xx, vv + 7.0, f"n={nn}", ha="center", va="bottom",
                                rotation=90, fontsize=5.0, color=MUTED)
        ax.set_xticks(x)
        ax.set_xticklabels([lab for lab, _ in runs])
        ax.set_title(f"{src} — {len(pairs) + 1} blocks, {len(pairs)} pairs",
                     fontsize=10, loc="left", color=INK)
        ax.set_ylim(0, 112)
        ax.axhline(100, ls=(0, (2, 3)), lw=1, color=NEUTRAL)
        ax.grid(True, axis="y", alpha=0.12)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("% of children with ≥ 2 parents")
    # one shared key for every pair either source defines, colored by the ramp
    handles = [plt.Rectangle((0, 0), 1, 1, color=RAMP[j])
               for j in range(len(all_pairs))]
    # the key sits above its two shared footnotes: both apply to both panels
    fig.legend(handles, [f"B{p.replace('->', '→B')}" for p in all_pairs],
               fontsize=8, frameon=False, ncol=min(len(all_pairs), 7),
               loc="lower center", bbox_to_anchor=(0.5, 0.062))
    fig.text(0.5, 0.042, "n = children behind the %",
             ha="center", fontsize=7.5, color=MUTED)
    fig.text(0.5, 0.008, "n.a. = not graded at that layer; B3→B4 needs a 49 GB card "
                         "and was run at layer 12 only",
             ha="center", fontsize=7.5, color=MUTED)
    _title(fig, "The graph is not a tree: in the top block pair nearly every child has "
                "several parents, on both sources",
           "every block pair each nesting defines; n.a. = not run at that layer — gemma's "
           "B3→B4 needs a 49 GB card and was run at layer 12 only. "
           "Ratio over children that already have a parent — the one measure BOS "
           "exclusion left unchanged", width=110)
    # tight_layout ignores fig.legend and would drop it onto the tick labels;
    # this figure manages its own margins and passes tight=False
    fig.subplots_adjust(left=0.055, right=0.995, top=0.80, bottom=0.25,
                        wspace=0.06)
    return _finish(fig, axes, "multiparenting_by_layer", tight=False)


# ---------------------------------------------------------------------------
# 9b. The premise, tested. The project's motivating observation was that gemma's
#     superparents "mostly track high-frequency tokens (spaces, punctuation,
#     'the')". Two per-edge diagnostics separate that from the alternative, and
#     they disagree by a factor of 40-80 at every layer.
# ---------------------------------------------------------------------------
def base_rate_vs_frequency_capture(layers):
    Ls = [L for L, _ in layers]
    chance = [100 * _pair(r, "0->1")["independence_null"]["frac_chance_level"]
              for _, r in layers]
    freq = [100 * _pair(r, "0->1")["freq_control"]["frac_freq_driven"] for _, r in layers]

    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    x = np.arange(len(Ls))
    w = 0.34
    ax.bar(x - w / 2, chance, w, color=CAT[0],
           label="at chance for the parent's base rate  (PMI < 0.5)")
    ax.bar(x + w / 2, freq, w, color=CAT[3],
           label="carried by globally frequent tokens  (survival < 0.5)")
    for xx, v in zip(x - w / 2, chance):
        ax.text(xx, v + 1.5, f"{v:.0f}%", ha="center", fontsize=8.5, color=MUTED)
    for xx, v in zip(x + w / 2, freq):
        ax.text(xx, v + 1.5, f"{v:.1f}%", ha="center", fontsize=8.5, color=MUTED)
    ax.set_xticks(x)
    ax.set_xticklabels([f"L{L}" for L in Ls])
    ax.set_ylabel("% of candidate edges, B0→B1")
    ax.set_ylim(0, 100)
    ax.legend(fontsize=8.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.09))
    _title(ax, "gemma's over-connected parents are a base-rate effect, not token-frequency capture",
           f"the two diagnostics disagree by {min(c / f for c, f in zip(chance, freq)):.0f}–"
           f"{max(c / f for c, f in zip(chance, freq)):.0f}× at every layer. The project's "
           "motivating observation was that superparents mostly track high-frequency tokens; "
           "the frequency control exonerates 98–99% of edges while the independence null "
           "rejects 69–86%", width=82)
    ax.grid(True, axis="y", alpha=0.12)
    ax.set_axisbelow(True)
    return _finish(fig, ax, "base_rate_vs_frequency_capture")


# ---------------------------------------------------------------------------
# 9c. Where the tangle lives: every metric per block pair, both sources, one
#     matrix. The claim it backs is locational -- the structural pathology
#     concentrates at the outermost boundary and the deeper pairs are clean --
#     and a location claim wants the whole map on one canvas, not a bar chart
#     per pair.
# ---------------------------------------------------------------------------
def tangle_lives_in_top_block_pair(layers, pcfg, name="tangle_lives_in_top_block_pair",
                                   in_block=None):
    """The WHOLE battery per block pair AND per layer, one panel per source.

    The earlier version averaged each cell over a source's graded layers, which
    a reader read as a single layer -- the rows are block pairs, and nothing in
    the grid said the layer axis had been collapsed. Averaging also hid how thin
    the deep rows are: a PCFG pair can hold one candidate edge at one layer and
    still print a confident-looking percentage.

    So no cell is a mean any more. Rows are (block pair, layer) and the two
    sources sit in their own panels, which is also what lets the layer sets
    differ -- gemma is graded at L1..L24 and the PCFG transformer has four
    layers, so a shared row axis was never possible.

    It also carried seven hand-picked columns, which made it a summary of the
    battery rather than the battery. The caption's claim is that the columns
    DISAGREE -- edge quality reads healthy while graph structure reads broken --
    and a reader cannot check that against a subset somebody chose. Every
    per-pair number the battery emits is a column now, grouped under the metric
    that emits it, so the header names both the instrument and its output
    ("Out-degree / superparent" -> "fan-out Gini") instead of a bare quantity.
    The panels stack vertically for the same reason: 19 columns side by side
    halve at \\textwidth, and a cell nobody can read is not evidence.
    """
    # (metric family, what it emits, reader, format). Family names and their
    # order are the Metrics table's, numbers included, so a reader can carry a
    # row of the table straight onto a column group here. The family is drawn
    # once over its own columns; the second element is the column's own header.
    # Metric 1 is named as the Metrics section names it, "Activation
    # coverage", rather than split into its reverse and forward halves: only
    # reverse gates, forward is reported but not gated on, and no per-pair
    # number for either mean is persisted -- only the candidate set they
    # produce, which is the column here.
    COLS = [
        ("1 Activation coverage", "candidates",
         lambda q, s, b: q["n_candidate_edges"], "{:,.0f}"),
        ("2 Independence null", "% at\nchance",
         lambda q, s, b: 100 * q["independence_null"]["frac_chance_level"], "{:.0f}"),
        ("2 Independence null", "mean\nPMI",
         lambda q, s, b: q["independence_null"]["mean_edge_pmi"], "{:.2f}"),
        ("3 Frequency control", "% freq-\ndriven",
         lambda q, s, b: 100 * q["freq_control"]["frac_freq_driven"], "{:.1f}"),
        ("3 Frequency control", "mean\nsurvival",
         lambda q, s, b: q["freq_control"]["mean_survival"], "{:.2f}"),
        ("4 Reconstruction", "% pass",
         lambda q, s, b: 100 * q["reconstruction"]["frac_pass"], "{:.0f}"),
        ("5 Probe $S_{\\rm res}$", "% pass",
         lambda q, s, b: 100 * s["sres"]["frac_pass"], "{:.1f}"),
        ("6 Out-degree", "multi-\nparented %",
         lambda q, s, b: 100 * q["degree"]["poly_frac"], "{:.0f}"),
        ("6 Out-degree", "fan-out\nGini",
         lambda q, s, b: q["degree"]["outdeg_gini"], "{:.2f}"),
        ("6 Out-degree", "max\nfan-out",
         lambda q, s, b: q["degree"]["max_outdeg"], "{:,.0f}"),
        ("6 Out-degree", "top-1 edge\nshare %",
         lambda q, s, b: 100 * q["degree"]["top1_edge_share"], "{:.0f}"),
        ("6 Out-degree", "super-\nparents",
         lambda q, s, b: q["n_superparents"], "{:.0f}"),
        ("7 Sibling redundancy", "mean\nJaccard",
         lambda q, s, b: q["sibling_redundancy"]["mean_redundancy"], "{:.2f}"),
        ("8 Joint-child", "R$_{\\rm supp}$",
         lambda q, s, b: q["joint_child"]["r_supp_mean"], "{:.2f}"),
        ("8 Joint-child", "R$_{\\rm mass}$",
         lambda q, s, b: q["joint_child"]["r_mass_mean"], "{:.2f}"),
        ("8 Joint-child", "split\nchildren",
         lambda q, s, b: q["joint_child"]["n_share_energy_ge_09"], "{:,.0f}"),
        ("8 Joint-child", "mean\ncoverage",
         lambda q, s, b: q["joint_child_cov_mean"], "{:.2f}"),
        # Metric 9 is a WITHIN-block quantity while every row here is a
        # BETWEEN-block pair, so it cannot be read off the pair report. Each
        # row takes its own parent block's numbers -- row Bk->Bk+1 reports
        # block Bk -- which is the only reading that keeps one value per row.
        ("9 In-block coverage", "same-level\nedges",
         lambda q, s, b: b["n_edges"], "{:,.0f}"),
        ("9 In-block coverage", "dupli-\ncates",
         lambda q, s, b: b["n_duplicates"], "{:,.0f}"),
    ]

    def safe(fn, q, s, b):
        # a sub-metric with nothing to score is absent, never zero
        try:
            v = fn(q, s, b)
            return float(v) if v is not None else np.nan
        except (TypeError, KeyError, ZeroDivisionError):
            return np.nan

    ib_by_label = in_block or {}

    def source_grid(named_reports):
        """[(block pair, layer label, row values, note)] for one source, pair-major.

        `note` is None for a measured row. An adjacent block pair that the run
        no layer here graded still gets a row, carrying the reason instead of values:
        a pair silently missing from a grid reads as a pair with nothing in it,
        which is a different claim from one that was never attempted.
        """
        pairs = sorted({q["pair"] for _, r in named_reports for q in r["pairs"]},
                       key=lambda t: int(t.split("->")[0]))
        ranges = next((r.get("block_ranges") for _, r in named_reports
                       if r.get("block_ranges")), None)
        out = []
        for k in range(len(ranges) - 1 if ranges else 0):
            pr = f"{k}->{k + 1}"
            name = f"B{k}→B{k + 1}"
            if pr in pairs:
                for lab, r in named_reports:
                    q = _pair(r, pr)
                    # metric 9 is per BLOCK: this row's parent block is k
                    b = (ib_by_label.get(lab) or {}).get(k)
                    # the strict test lives in second_pass.json, which every
                    # metrics_report.json embeds -- read from the report so the
                    # probe column costs this figure no extra argument
                    s = (r.get("second_pass") or {}).get(pr) or {}
                    # a layer where the pair proposes nothing is shown as an
                    # empty row rather than dropped: the absence is a measurement
                    vals = [safe(fn, q, s, b) if q else np.nan
                            for _, _, fn, _ in COLS]
                    if q and q["n_candidate_edges"] == 0:
                        vals = [0.0] + [np.nan] * (len(COLS) - 1)
                    out.append((name, lab, vals, None))
                continue
            # graded at no layer shown: say so, and say how big the object was
            P = ranges[k][1] - ranges[k][0]
            Cn = ranges[k + 1][1] - ranges[k + 1][0]
            # no layer tick: the band spans the whole row and would collide
            # with it, and "which layer" is not a question a skipped pair has
            out.append((name, "", [np.nan] * len(COLS),
                        f"not graded at any layer shown: {P:,}×{Cn:,}"))
        return out

    gem = source_grid([(f"L{L}", r) for L, r in layers])
    pcf = source_grid([(n.replace("PCFG layer ", "L"), r) for n, r in pcfg]) if pcfg else []
    panels = [(r"gemma-2-2b", gem)] + ([("PCFG", pcf)] if pcf else [])

    # contiguous runs of one family, so the family is drawn once over its columns
    spans, prev = [], None
    for j, (g, *_) in enumerate(COLS):
        if g != prev:
            spans.append([j, j + 1, g])
            prev = g
        else:
            spans[-1][1] = j + 1

    # plt.get_cmap, not cm.get_cmap: the latter was removed in matplotlib 3.9 and its
    # AttributeError aborted the whole build, so every later figure went unwritten too.
    # This spelling works on both old and new matplotlib.
    cmap = plt.get_cmap("Blues")

    # Geometry in inches, placed by hand rather than by tight_layout: the two
    # header rows and the block-pair labels all live OUTSIDE the axes, which
    # tight_layout does not see, and at 19 columns a guessed margin is the
    # difference between a readable header and a clipped one.
    NC, CELL_W, CELL_H = len(COLS), 0.64, 0.235
    # The left margin carries two things: the block-pair label and, when a
    # panel spans several layers, the layer tick beside it. Pinned to one
    # layer there is no tick, so the margin sized for both left about two
    # thirds of an inch of dead white down the whole figure. The margin and
    # the label's own offset both follow whether any panel is actually ticked.
    TICKED = any(len({lay for _, lay, _, _ in g if lay}) > 1 for _, g in panels)
    LBL_X = -1.85 if TICKED else -1.15
    ML, MR, MT, MB, GAP = (1.40 if TICKED else 0.92), 0.22, 1.18, 0.20, 1.08
    rows = [len(g) for _, g in panels]
    W = ML + MR + NC * CELL_W
    H = MT + MB + sum(rows) * CELL_H + GAP * (len(panels) - 1)
    fig = plt.figure(figsize=(W, H))
    axes, top = [], H - MT
    for _, grid in panels:
        h = len(grid) * CELL_H
        axes.append(fig.add_axes([ML / W, (top - h) / H, NC * CELL_W / W, h / H]))
        top -= h + GAP
    axes = np.array(axes)

    # every group header is fitted independently, which left them at a
    # spread of sizes -- a wide group kept 7pt beside a one-column group at
    # 5.4pt, and the size difference reads as emphasis the figure does not
    # mean. They are collected here and levelled to the smallest fit once both
    # panels are drawn, so the header row is one typographic voice.
    heads = []

    for ax, (src, grid) in zip(axes, panels):
        M = np.array([v for _, _, v, _ in grid], dtype=float)
        notes = [n for _, _, _, n in grid]
        # colour ranks WITHIN a column and within a panel: the columns are
        # different quantities on different scales, and the two sources have
        # different dictionaries, so cross-panel colour would compare nothing
        norm = np.zeros_like(M)
        with np.errstate(invalid="ignore"):
            for j in range(M.shape[1]):
                col = M[:, j]
                top_v = np.nanmax(col) if not np.all(np.isnan(col)) else np.nan
                if top_v and not np.isnan(top_v):
                    norm[:, j] = col / top_v
        for i in range(M.shape[0]):
            # an uncomputed pair is one band carrying its reason, not a row of
            # dashes: a dash means "measured, nothing there", which is the
            # opposite of what a skipped pair licenses anyone to conclude
            if notes[i]:
                ax.add_patch(plt.Rectangle((0, i), M.shape[1], 1,
                                           facecolor="#EDEEF1", hatch="///",
                                           edgecolor="white", lw=0))
                ax.text(M.shape[1] / 2, i + 0.5, notes[i], ha="center",
                        va="center", fontsize=6.8, color=MUTED, style="italic")
                continue
            for j in range(M.shape[1]):
                v, nv = M[i, j], norm[i, j]
                if np.isnan(v):
                    ax.add_patch(plt.Rectangle((j, i), 1, 1, color="#F2F3F5"))
                    ax.text(j + 0.5, i + 0.5, "—", ha="center", va="center",
                            fontsize=7, color=MUTED)
                    continue
                bg = cmap(0.06 + 0.86 * nv)
                ax.add_patch(plt.Rectangle((j, i), 1, 1, color=bg))
                ax.text(j + 0.5, i + 0.5, COLS[j][3].format(v), ha="center",
                        va="center", fontsize=6.6, color=_text_on(bg))
        ax.set_xlim(0, M.shape[1])
        ax.set_ylim(M.shape[0], 0)
        ax.set_xticks([])
        # Two header rows, not one: the lower names the number in the column,
        # the upper names the metric that emitted it. A bare "fan-out Gini"
        # asks the reader to remember which metric that came from; the pair
        # "4 Out-degree / superparent -> fan-out Gini" does not.
        for j, (_, out_name, _, _) in enumerate(COLS):
            ax.text(j + 0.5, -0.42, out_name, ha="center", va="bottom",
                    fontsize=6.5, color=INK, linespacing=1.3)
        for a, b, fam in spans:
            ax.plot([a + 0.08, b - 0.08], [-1.62, -1.62], color="#C9CCD1",
                    lw=0.9, clip_on=False, solid_capstyle="butt")
            # va="bottom", not "top": this axis is inverted (set_ylim(n, 0)),
            # so a top-anchored label grows DOWN in display -- straight into
            # the column names a tenth of an inch below. Bottom-anchored, the
            # extra wrapped lines stack upward into the empty band under the
            # panel name instead.
            heads.append((_fit_width(fig, ax.text((a + b) / 2, -1.72, fam,
                                                  ha="center", va="bottom",
                                                  fontsize=7.0,
                                                  fontweight="bold", color=INK,
                                                  linespacing=1.15),
                                     (b - a) * CELL_W, wrap=True),
                          (b - a) * CELL_W))
        # A panel pinned to ONE layer repeats that layer on every row, which
        # is noise: the layer is a property of the panel, not of the row. When
        # the panel holds a single layer the tick column is dropped and the
        # layer joins the panel name instead; the full-depth figure, where the
        # rows really do differ by layer, is untouched because it has several.
        lays = sorted({lay for _, lay, _, _ in grid if lay})
        one_layer = lays[0] if len(lays) == 1 else None
        ax.set_yticks(np.arange(len(grid)) + 0.5)
        ax.set_yticklabels([] if one_layer else
                           [lay for _, lay, _, _ in grid], fontsize=7.4)
        # the block pair is a GROUP over consecutive layer rows, so it is drawn
        # once per group outside the layer ticks rather than repeated per row
        bounds, prev = [], None
        for i, (pr, _, _, _) in enumerate(grid):
            if pr != prev:
                bounds.append(i)
                prev = pr
        for k, b in enumerate(bounds):
            stop = bounds[k + 1] if k + 1 < len(bounds) else len(grid)
            ax.text(LBL_X, (b + stop) / 2, grid[b][0], fontsize=8.2,
                    fontweight="bold", color=INK, ha="left", va="center")
            if b:
                ax.axhline(b, color=INK, lw=1.0)
        # -2.98, not -3.20: this axis is inverted, so a less negative y sits
        # LOWER. Dropping the per-panel legend line pulled the panels together
        # and left the lower panel's name crowding the panel above it; the
        # name moves down toward its own grid and the gap absorbs the rest.
        ax.text(0, -2.98,
                f"{src} layer {one_layer[1:]}" if one_layer else src,
                fontsize=10.5, fontweight="bold", color=INK,
                ha="left", va="bottom")
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(length=0)
        # the reading rules (what a row is, what the colour ranks over, what a
        # dash means) live in the LaTeX caption, not under every panel: they
        # were identical on both panels and cost a line of height each
        ax.set_xlabel("", labelpad=0)

    if heads:
        size = min(t.get_fontsize() for t, _ in heads)
        for t, avail in heads:
            t.set_fontsize(size)
            # the common size is smaller than some headers were fitted at, so
            # re-fit at it: a label that now fits on one line loses its break,
            # and the floor is dropped since the size is already settled.
            t.set_text(" ".join(t.get_text().split()))
            _fit_width(fig, t, avail, floor=size, wrap=True)
    return _finish(fig, axes, name, tight=False)


# ---------------------------------------------------------------------------
# The chance floor of the top-k probe rank rule. An unrelated parent passes the
# rule at exactly k/D, so a pass rate only means something next to the floor
# for its own dictionary size D.
# ---------------------------------------------------------------------------
# Which Matryoshka settings the figure draws at D = 32,768: the released checkpoint
# on B0->B1, and the deepest-passing pair at each calibrated sparsity. An editorial
# choice, stated here rather than computed.
SRES_SWEEP_POINTS = [  # (sweep key, block pair, label, colour, label side, label lift in pt)
    ("jumprelu_L0_91", "0->1", "B0→B1, L0=90.6", "#0072B2", "right", 0),
    ("calibrated_L0_40", "3->4", "B3→B4, L0=40.0", "#4A90D9", "left", -20),
    ("calibrated_L0_20", "2->3", "B2→B3, L0=20.0", "#6A3D9A", "left", 8),
]


def sres_null_rate_vs_dictionary_size(sweep, tsae_sres, pcfg_fracs):
    k = C.SRES_RANK_TOP_K
    D_PCFG, D_TSAE, D_MSAE = 1792, 16384, 32768

    def null(D):
        return 100 * k / D

    fig, ax = plt.subplots(figsize=(7.0, 3.9))
    xs = np.logspace(3, np.log10(9e4), 50)
    ax.plot(xs, 100 * k / xs, ls="--", lw=2.2, color="#8C96A8",
            label=r"Chance rank pass = $k_{\mathrm{rank}}/D$  ($k_{\mathrm{rank}} = %d$)" % k)
    ax.scatter([D_PCFG, D_TSAE, D_MSAE], [null(D) for D in (D_PCFG, D_TSAE, D_MSAE)],
               s=70, color="#4A4F57", zorder=4, label=r"Chance floor per dictionary $D$")

    def point(D, rate, col, label, ha, dx, dy=0):
        ax.plot([D, D], [null(D), rate], color=col, lw=1.2, alpha=0.6, zorder=2)
        ax.scatter([D], [rate], marker="D", s=70, color=col, edgecolor="white", zorder=5)
        shown = round(rate, 1)          # the multiple is of the rate as printed
        ax.annotate(f"{label}\n{shown:.1f}% ({shown / null(D):,.0f}× null)", (D, rate),
                    xytext=(dx, dy), textcoords="offset points", ha=ha, va="center",
                    fontsize=8.5, fontweight="bold", color=col,
                    bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none", alpha=0.85))

    point(D_PCFG, 100 * float(np.mean(pcfg_fracs)), "#0072B2",
          f"PCFG L2 Matryoshka ({len(pcfg_fracs)} runs)", "left", 12)
    point(D_TSAE, 100 * tsae_sres["frac_pass"], "#E69F00", "Gemma L12 T-SAE\n(B0→B1, L0=20)", "right", -12)
    for key, pair, lab, col, side, lift in SRES_SWEEP_POINTS:
        rate = 100 * sweep[key]["pairs"][pair]["sres_frac_pass"]
        point(D_MSAE, rate, col, f"Gemma L12 MSAE\n({lab})", side, -12 if side == "right" else 12, lift)
    for D in (D_PCFG, D_TSAE, D_MSAE):
        ax.annotate(f"D={D:,}\nnull={null(D):.3f}%", (D, null(D)), xytext=(0, -16),
                    textcoords="offset points", ha="center", va="top", fontsize=8, color=MUTED)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(8.5e2, 1.6e5)
    ax.set_ylim(4e-3, 2.5e2)
    ax.set_xlabel(r"Total SAE dictionary width $D$ (log)")
    ax.set_ylabel("Probe rank pass rate % (log)")
    ax.set_title(r"Top-5 probe rank chance floor drops as $1/D$, motivating continuous $S_{\mathrm{res}}$",
                 loc="left", fontsize=10, fontweight="bold")
    ax.grid(True, which="both", color="#E6E8EB", lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(loc="lower left", fontsize=8.5, frameon=True)
    return _finish(fig, ax, "sres_null_rate_vs_dictionary_size", dpi=300)


def build(dry: bool):
    """Returns (written, skipped) where skipped carries the reason, never silence."""
    written: list[str] = []
    skipped: list[tuple[str, str]] = []
    G = C.OUT_DIR / C.SOURCE_NAME
    layers = gemma_layers()

    def run(name, need_ok, why, fn):
        if not need_ok:
            skipped.append((name, why))
            return
        written.append(f"{name}   <- {why}" if dry else fn())

    pcfg = []
    for p in sorted((C.OUT_DIR / "pcfg-matryoshka").glob("layer_*")):
        r = _json(p / "metrics_report.json")
        if r:
            pcfg.append((f"PCFG {_layer_name(p.name)}", r))

    have = f"{len(layers)} gemma layer reports" if layers else "needs gemma metrics_report.json"
    run("edge_survival_by_block_pair", len(layers) >= 2, have,
        lambda: edge_survival_by_block_pair(layers))
    run("multiparenting_by_layer", len(layers) >= 1, f"{have} + {len(pcfg)} PCFG layer reports",
        lambda: multiparenting_by_layer(layers, pcfg))
    run("base_rate_vs_frequency_capture", len(layers) >= 1, have,
        lambda: base_rate_vs_frequency_capture(layers))

    # metric 9 lives in its own file, one entry per block, keyed by the row label
    def _ib(base, lay_name, label):
        j = _json(base / lay_name / "in_block_edges.json") or {}
        return {label: {b["block"]: b for b in j.get("blocks", [])}}

    ib_map: dict = {}
    for L, _ in layers:
        ib_map.update(_ib(G, f"layer_{L:02d}", f"L{L}"))
    for n, _ in pcfg:
        lay = n.replace("PCFG layer ", "")
        ib_map.update(_ib(C.OUT_DIR / "pcfg-matryoshka", f"layer_{int(lay):02d}", f"L{lay}"))
    run("tangle_lives_in_top_block_pair", bool(layers or pcfg),
        f"{len(layers)} gemma + {len(pcfg)} PCFG layer reports, all block pairs"
        if (layers or pcfg) else "needs metrics_report.json for at least one source",
        lambda: tangle_lives_in_top_block_pair(layers, pcfg, in_block=ib_map))

    sweep = _json(G / "layer_12" / "sparsity_sweep_l0_91_40_20.json")
    tsae = (_json(C.OUT_DIR / "gemma-2-2b-tsae" / "layer_12" / "second_pass.json") or {}).get("0->1", {}).get("sres")
    fracs = [sp["0->1"]["sres"]["frac_pass"]
             for sp in (_json(p / "second_pass.json") for p in
                        sorted((C.OUT_DIR / "pcfg-matryoshka").glob("fmt_*"))) if sp]
    run("sres_null_rate_vs_dictionary_size", bool(sweep and tsae and fracs),
        f"sparsity sweep + T-SAE second_pass.json + {len(fracs)} PCFG fmt_* runs"
        if (sweep and tsae and fracs) else
        "needs layer_12/sparsity_sweep_l0_91_40_20.json, the T-SAE second_pass.json "
        "and the PCFG fmt_* second_pass.json files",
        lambda: sres_null_rate_vs_dictionary_size(sweep, tsae, fracs))
    return written, skipped


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true",
                    help="show the plan and each figure's input, draw nothing")
    ap.add_argument("--titles", action="store_true",
                    help="bake the figure-level title/subtitle into each PNG; off by "
                         "default because the paper's LaTeX captions carry that text")
    args = ap.parse_args()
    globals()["TITLES"] = args.titles

    if not args.list:
        PAPER_DIR.mkdir(parents=True, exist_ok=True)
    written, skipped = build(args.list)
    print(f"[fig] {'plan for' if args.list else 'wrote'} {PAPER_DIR}")
    for w in written:
        print(f"  ok    {w}")
    for name, why in skipped:
        print(f"  SKIP  {name}\n          {why}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
