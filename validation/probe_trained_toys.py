#!/usr/bin/env python3
"""Evaluate raw and unit-norm linear-probe alignment (S_res) on trained 20-feature toy SAEs.

Rebuilds the deterministic 200k-draw token stream fed to `collect()` on the standard
20-feature tree, verifies exact per-latent firing counts against `toy_stats.pt`, and
computes both raw (`d_c* . d_f`) and unit-normalized (`d_c* . d_f / ||d_f||_2`) probe
alignment scores and top-k ranks across all candidate and non-candidate block pairs.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import config as C  # noqa: E402
from metrics import coverage_legs, independence_scores, keep_edges, train_probe  # noqa: E402


def toy_tokens(
    samples: int,
    context: int,
    seed: int,
    build_tree_fn,
    n_features_fn,
    sample_fn,
    distinct_patterns_fn,
) -> torch.Tensor:
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    tree = build_tree_fn()
    gt = sample_fn(tree, samples, n_features_fn(tree), gen)
    vocab, ids = distinct_patterns_fn(gt)
    usable = (ids.numel() // context) * context
    return vocab.float()[ids[:usable]]


def rank_of(corr: torch.Tensor, idx: int) -> int:
    order = torch.argsort(corr, descending=True)
    return int((order == idx).nonzero()[0, 0])


def probe_run(
    name: str,
    x: torch.Tensor,
    pipe_dir: Path,
    ckpt_path: Path,
    load_checkpoint_fn,
    toy_sae_cls,
) -> dict:
    stats = torch.load(pipe_dir / name / "toy_stats.pt", map_location="cpu", weights_only=False)
    cfg = stats["config"]
    parents, children = cfg["block_indices"]
    match, truth = cfg["match"], {tuple(e) for e in cfg["true_edges"]}

    w, sae_cfg = load_checkpoint_fn(ckpt_path, x.shape[1])
    sae = toy_sae_cls(w, sae_cfg)
    with torch.no_grad():
        acts = sae.encode(x)
    fires = acts > cfg["fire_threshold"]

    got = fires.sum(0).double()
    want = stats["fire_count"].double()
    if int(stats["total_tokens"]) != x.shape[0] or not torch.equal(got, want):
        bad = (got != want).nonzero().flatten().tolist()
        raise SystemExit(
            f"{name}: rebuilt stream mismatch (tokens {x.shape[0]} vs {int(stats['total_tokens'])}, latents {bad})"
        )

    fire = stats["fire_count"].double()
    fire_p, fire_c = fire[parents], fire[children]
    cofire = stats["cofire"]["0->1"].double()
    R, _ = coverage_legs(cofire, fire_p, fire_c)
    cand = keep_edges(
        R, fire_p, fire_c, C.EDGE_TAU, C.MIN_FIRE_COUNT, cofire=cofire, min_joint=C.MIN_JOINT
    )
    pmi = independence_scores(cofire, fire_p, fire_c, int(stats["total_tokens"]), C.MIN_JOINT)["pmi"]

    W = w["W_dec"].double()
    W_unit = W / W.norm(dim=1, keepdim=True).clamp(min=1e-12)
    k = C.SRES_RANK_TOP_K

    pairs = []
    for cl, gc in enumerate(children):
        if int(fire_c[cl]) < C.MIN_PROBE_POS:
            probe = None
        else:
            probe = train_probe(
                x,
                fires[:, gc],
                seed=gc,
                neg_ratio=C.SRES_NEG_RATIO,
                max_tokens=C.SRES_MAX_PROBE_TOKENS,
                min_neg=C.SRES_MIN_NEG,
                steps=C.SRES_STEPS,
                lr=C.SRES_LR,
            )
        corr_raw = probe.double() @ W.T if probe is not None else None
        corr_unit = probe.double() @ W_unit.T if probe is not None else None
        for pl, gp in enumerate(parents):
            row = {
                "parent": gp,
                "child": gc,
                "true_edge": (match[gp], match[gc]) in truth,
                "candidate": bool(cand[pl, cl]),
                "shortlist": bool(cand[pl, cl] and pmi[pl, cl] > 0),
                "R": float(R[pl, cl]),
                "pmi": float(pmi[pl, cl]),
                "testable": probe is not None,
            }
            if probe is not None:
                for tag, corr in (("raw", corr_raw), ("unit", corr_unit)):
                    rp, rc = rank_of(corr, gp), rank_of(corr, gc)
                    row.update(
                        {
                            f"s_res_{tag}": float(min(corr[gp], corr[gc])),
                            f"parent_rank_{tag}": rp,
                            f"child_rank_{tag}": rc,
                            f"pass_{tag}": rp < k and rc < k,
                        }
                    )
            pairs.append(row)

    def summary(rows):
        t = [r for r in rows if r["testable"]]
        med = lambda key: float(torch.tensor([r[key] for r in t]).median()) if t else float("nan")  # noqa: E731
        return {
            "n": len(rows),
            "n_testable": len(t),
            "n_true": sum(r["true_edge"] for r in rows),
            "median_s_res_unit": med("s_res_unit"),
            "median_s_res_raw": med("s_res_raw"),
            "pass_unit": sum(r["pass_unit"] for r in t),
            "pass_raw": sum(r["pass_raw"] for r in t),
        }

    return {
        "run": name,
        "tokens": x.shape[0],
        "D": W.shape[0],
        "top_k": k,
        "chance_pass_rate_one_latent": k / W.shape[0],
        "decoder_norm": {
            "min": float(W.norm(dim=1).min()),
            "median": float(W.norm(dim=1).median()),
            "max": float(W.norm(dim=1).max()),
        },
        "fire_counts_match_stats": True,
        "candidates": summary([r for r in pairs if r["candidate"]]),
        "non_candidates": summary([r for r in pairs if not r["candidate"]]),
        "true_edges": summary([r for r in pairs if r["true_edge"]]),
        "pairs": pairs,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--umbrella-root",
        type=Path,
        default=REPO_ROOT.parent,
        help="Parent directory containing adapters/, contracts/, and sae-training/ when running live.",
    )
    ap.add_argument(
        "--pipe-dir",
        type=Path,
        default=REPO_ROOT / "outputs" / "toy-temporal" / "pipeline",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "outputs" / "toy-temporal" / "toy_probe",
    )
    ap.add_argument(
        "--runs",
        nargs="+",
        default=["matryoshka_toy", "tsaeip_s0", "tsaeip_s1", "tsaeip_s2"],
    )
    ap.add_argument("--samples", type=int, default=200_000)
    ap.add_argument("--context", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    sae_train_dir = args.umbrella_root / "sae-training"
    if sae_train_dir.is_dir():
        os.environ.setdefault("EXP0_SAE_TRAINING", str(sae_train_dir))
    for sub in ("contracts", "adapters"):
        cand_dir = args.umbrella_root / sub
        if cand_dir.is_dir() and str(cand_dir) not in sys.path:
            sys.path.insert(0, str(cand_dir))

    from from_toy import ToySAE, distinct_patterns, load_checkpoint
    from validation.calibrate_on_trained_toy import build_tree, n_features, sample

    ckpts = {
        "matryoshka_toy": REPO_ROOT / "outputs" / "toy_trained" / "matryoshka_toy",
        "tsaeip_s0": args.umbrella_root / "sae-training" / "checkpoints" / "temporal_toy" / "seed0_tsaeip_temporal",
        "tsaeip_s1": args.umbrella_root / "sae-training" / "checkpoints" / "temporal_toy" / "seed1_tsaeip_temporal",
        "tsaeip_s2": args.umbrella_root / "sae-training" / "checkpoints" / "temporal_toy" / "seed2_tsaeip_temporal",
    }

    x = toy_tokens(
        args.samples, args.context, args.seed, build_tree, n_features, sample, distinct_patterns
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name in args.runs:
        out = probe_run(name, x, args.pipe_dir, ckpts[name], load_checkpoint, ToySAE)
        path = args.out_dir / f"{name}.json"
        path.write_text(json.dumps(out, indent=1))
        c = out["candidates"]
        print(
            f"[probe_trained_toys] {name}: candidates={c['n']} (true={c['n_true']}), "
            f"median unit S_res={c['median_s_res_unit']:.3f}, raw={c['median_s_res_raw']:.3f}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
