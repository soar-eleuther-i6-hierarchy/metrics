#!/usr/bin/env python3
"""Compare the flat SAE baseline (Gemma Scope, blocks by firing frequency) with the two
released hierarchical SAEs, on B0->B1 of gemma-2-2b layer 12, 400 pile-10k documents cut
at 128 tokens. Uses the same summary as compare_long_context.py.

    python3 -m validation.compare_flat_baseline

Run flat_sae_baseline.py first (four runs). Writes
outputs/gemma-2-2b/layer_12/flat_baseline_comparison.{json,md}.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from validation.compare_long_context import summarize  # noqa: E402
from validation.extra_runs_paths import GEMMA_L12, RUNS_DIR, TSAE_L12  # noqa: E402

FLAT = RUNS_DIR / "flat-baseline"
RUNS = {
    "Matryoshka (released, 128x384)": GEMMA_L12,
    "Flat L0 22, 128x384 by frequency": FLAT / "flat-l022-matryoshka" / "layer_12",
    "Flat L0 82, 128x384 by frequency": FLAT / "flat-l082-matryoshka" / "layer_12",
    "T-SAE (released, 3276x13108)": TSAE_L12,
    "Flat L0 22, 3276x13108 by frequency": FLAT / "flat-l022-tsae" / "layer_12",
    "Flat L0 82, 3276x13108 by frequency": FLAT / "flat-l082-tsae" / "layer_12",
}
KEYS = ["tokens", "candidates", "median_parent_rate", "median_pmi", "share_at_chance_pmi_below_0.5",
        "median_sres_probe_scored", "funnel_counts_5_stages", "valid_share",
        "children_with_2plus_parents_among_candidates"]


def main() -> None:
    res = {}
    for name, d in RUNS.items():
        s = summarize(d)
        res[name] = None if s is None else {k: s.get(k) for k in KEYS}
    (GEMMA_L12 / "flat_baseline_comparison.json").write_text(json.dumps(res, indent=2))
    names = [n for n in res if res[n]]
    lines = ["| quantity | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for k in KEYS:
        cells = [f"{res[n][k]:.3f}" if isinstance(res[n][k], float) else str(res[n][k]) for n in names]
        lines.append(f"| {k} | " + " | ".join(cells) + " |")
    (GEMMA_L12 / "flat_baseline_comparison.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
