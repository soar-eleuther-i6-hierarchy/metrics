"""Three-regime inference sparsity audit on Gemma-2-2B Layer 12 Matryoshka SAE
(Table 3, Figure 3d, and Appendix Figure 10).

Evaluates all four adjacent Matryoshka block pairs (B0->B1 through B3->B4) and exact
five-gate survival counts across three global activation thresholds on cached Layer-12
residual activations:
  1. Exported SAELens JumpReLU threshold (theta = 2.84, L0 = 90.6)
  2. Empirical BatchTopK training target k = 40 (theta = 5.25, L0 = 40.0)
  3. T-SAE-matched sparsity k = 20 (theta = 8.69, L0 = 20.0)

Usage:
    python3 validation/sparsity_sweep_gemma_l12.py \
        --stats outputs/gemma-2-2b/layer_12/exp0_stats.pt \
        --shard outputs/gemma-2-2b/layer_12/token_cache/shard_0000.pt \
        --sae-weights /path/to/sae_weights.safetensors \
        --out outputs/gemma-2-2b/layer_12/sparsity_sweep_l0_91_40_20.json

Also writes the per-edge values behind those summaries (parent and child ids, parent
firing rate, PMI, and S_res with its rank verdict) to --per-edge-out.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config as C  # noqa: E402
from metrics import (  # noqa: E402
    coverage_legs,
    edge_reconstruction_condition,
    frequency_controlled_coverage,
    keep_edges,
    sres_rank_check,
    train_probe,
)
from metrics.independence_null import independence_scores  # noqa: E402


def global_topk_threshold(
    resid: torch.Tensor,
    W_enc: torch.Tensor,
    b_enc: torch.Tensor,
    b_dec: torch.Tensor,
    k_target: int,
    chunk: int = 2048,
) -> float:
    """Exact scalar threshold achieving mean L0 = k_target across all N tokens."""
    n_tok = resid.shape[0]
    top_vals = []
    k_buf = min(max(k_target * 4, 80), W_enc.shape[1])
    with torch.no_grad():
        for s in range(0, n_tok, chunk):
            x = resid[s : min(s + chunk, n_tok)]
            pre = torch.relu((x - b_dec) @ W_enc + b_enc)
            tv, _ = torch.topk(pre, k=k_buf, dim=1)
            top_vals.append(tv.reshape(-1))
    vals_sorted, _ = torch.sort(torch.cat(top_vals), descending=True)
    return float(vals_sorted[k_target * n_tok])


@torch.no_grad()
def evaluate_threshold_regime(
    resid: torch.Tensor,
    tok_bucket: torch.Tensor,
    W_enc: torch.Tensor,
    b_enc: torch.Tensor,
    W_dec: torch.Tensor,
    b_dec: torch.Tensor,
    thr: torch.Tensor | float,
) -> dict:
    """Compute per-pair metric summaries, probe S_res, and exact 5-gate survival counts."""
    N = resid.shape[0]
    D = W_dec.shape[0]
    ranges = C.BLOCK_RANGES
    pairs = [(0, 1), (1, 2), (2, 3), (3, 4)]
    K = C.N_FREQ_BUCKETS
    d_norm2 = (W_dec * W_dec).sum(dim=1)
    child_blocks = [1, 2, 3, 4]

    fire_count = torch.zeros(D, dtype=torch.float64)
    cofire = {
        pr: torch.zeros(ranges[pr[0]][1] - ranges[pr[0]][0], ranges[pr[1]][1] - ranges[pr[1]][0], dtype=torch.float32)
        for pr in pairs
    }
    err_sum_c = {b: torch.zeros(ranges[b][1] - ranges[b][0], dtype=torch.float64) for b in child_blocks}
    g_child_sum = {b: torch.zeros(ranges[b][1] - ranges[b][0], dtype=torch.float64) for b in child_blocks}
    fire_c_by_bucket = {b: torch.zeros(K, ranges[b][1] - ranges[b][0], dtype=torch.float64) for b in child_blocks}

    total_sq_err = 0.0
    total_var = float((resid - resid.mean(dim=0, keepdim=True)).pow(2).sum())
    row_chunks, col_chunks = [], []
    chunk = 2048

    for start in range(0, N, chunk):
        end = min(start + chunk, N)
        x = resid[start:end]
        tb = tok_bucket[start:end]
        bsel = [(tb == k).double() for k in range(K)]

        pre = torch.relu((x - b_dec) @ W_enc + b_enc)
        feats = pre * (pre > thr)
        fired_bool = feats > C.FIRE_THRESHOLD
        nz = torch.nonzero(fired_bool, as_tuple=False)
        row_chunks.append((nz[:, 0] + start).to(torch.int32))
        col_chunks.append(nz[:, 1].to(torch.int32))

        resid_err = x - (feats @ W_dec + b_dec)
        err_tok = (resid_err * resid_err).sum(dim=1).double()
        total_sq_err += float(err_tok.sum())
        g = (2.0 * feats * (resid_err @ W_dec.T) + feats.pow(2) * d_norm2).double()

        fired_f32 = fired_bool.float()
        fired_f64 = fired_bool.double()
        fire_count += fired_f64.sum(dim=0)

        for (p, c) in pairs:
            ps, pe = ranges[p]; cs, ce = ranges[c]
            cofire[(p, c)] += fired_f32[:, ps:pe].T @ fired_f32[:, cs:ce]
        for b in child_blocks:
            cs, ce = ranges[b]
            fc = fired_f64[:, cs:ce]
            err_sum_c[b] += fc.T @ err_tok
            g_child_sum[b] += (fc * g[:, cs:ce]).sum(dim=0)
            for k in range(K):
                fire_c_by_bucket[b][k] += (fc * bsel[k].unsqueeze(1)).sum(dim=0)

    pair_masks, cand_edges = {}, {}
    for (p, c) in pairs:
        ps, pe = ranges[p]; cs, ce = ranges[c]
        fp, fc = fire_count[ps:pe], fire_count[cs:ce]
        co = cofire[(p, c)].double()
        R, _ = coverage_legs(co, fp, fc)
        m1 = keep_edges(R, fp, fc, C.EDGE_TAU, C.MIN_FIRE_COUNT, cofire=co, min_joint=C.MIN_JOINT)
        pair_masks[(p, c)] = m1
        pts = torch.nonzero(m1, as_tuple=False)
        cand_edges[(p, c)] = (pts[:, 0], pts[:, 1])

    gp_cand = {pr: torch.zeros(cand_edges[pr][0].numel(), dtype=torch.float64) for pr in pairs}
    cob_cand = {pr: torch.zeros(K, cand_edges[pr][0].numel(), dtype=torch.float64) for pr in pairs}
    for start in range(0, N, chunk):
        end = min(start + chunk, N)
        x = resid[start:end]
        tb = tok_bucket[start:end]
        bsel = [(tb == k).double() for k in range(K)]
        pre = torch.relu((x - b_dec) @ W_enc + b_enc)
        feats = pre * (pre > thr)
        fired_f64 = (feats > C.FIRE_THRESHOLD).double()
        resid_err = x - (feats @ W_dec + b_dec)
        g = (2.0 * feats * (resid_err @ W_dec.T) + feats.pow(2) * d_norm2).double()
        for (p, c) in pairs:
            pi, ci = cand_edges[(p, c)]
            if pi.numel() == 0:
                continue
            ps, pe = ranges[p]; cs, ce = ranges[c]
            fp_e = fired_f64[:, ps:pe][:, pi]
            fc_e = fired_f64[:, cs:ce][:, ci]
            gp_cand[(p, c)] += (g[:, ps:pe][:, pi] * fc_e).sum(dim=0)
            both = fp_e * fc_e
            for k in range(K):
                cob_cand[(p, c)][k] += (both * bsel[k].unsqueeze(1)).sum(dim=0)

    all_rows = torch.cat(row_chunks)
    all_cols = torch.cat(col_chunks)
    order = torch.argsort(all_cols)
    sorted_rows = all_rows[order].long()
    counts_per_feat = torch.bincount(all_cols[order].long(), minlength=D)
    offsets = torch.zeros(D + 1, dtype=torch.long)
    offsets[1:] = torch.cumsum(counts_per_feat, dim=0)

    def feat_mask(fid: int) -> torch.Tensor:
        m = torch.zeros(N, dtype=torch.bool)
        s, e = int(offsets[fid]), int(offsets[fid + 1])
        if e > s:
            m[sorted_rows[s:e]] = True
        return m

    out_pairs = {}
    for (p, c) in pairs:
        key = f"{p}->{c}"
        ps, pe = ranges[p]; cs, ce = ranges[c]
        fp, fc = fire_count[ps:pe], fire_count[cs:ce]
        co = cofire[(p, c)].double()
        m1 = pair_masks[(p, c)]
        pi, ci = cand_edges[(p, c)]
        pmi_full = independence_scores(co, fp, fc, N, C.MIN_JOINT)["pmi"]

        gp_mat = torch.zeros_like(co)
        gp_mat[pi, ci] = gp_cand[(p, c)]
        rec = edge_reconstruction_condition(err_sum_c[c], gp_mat, g_child_sum[c], C.RECON_REL_GAIN_MIN)

        cob_mat = torch.zeros(K, pe - ps, ce - cs, dtype=torch.float64)
        cob_mat[:, pi, ci] = cob_cand[(p, c)]
        surv = frequency_controlled_coverage(cob_mat, fire_c_by_bucket[c], m1, min_fire_low=C.FREQ_MIN_FIRE_LOW)["survival"]

        cg_e = rec["child_gain"][ci]
        pg_e = rec["parent_gain"][pi, ci]
        pmi_e = pmi_full[pi, ci]
        surv_e = surv[pi, ci]
        surv_valid = surv_e[~torch.isnan(surv_e)]
        fp_rate_e = fp[pi] / N

        g2 = m1 & (pmi_full >= 0.5)
        g3 = g2 & (~torch.isnan(surv)) & (surv >= 0.5)
        g4 = g3 & rec["passes"]

        shortlist = m1 & (pmi_full > 0.0)
        child_locals = torch.nonzero(shortlist.any(dim=0)).flatten()
        child_locals = child_locals[fc[child_locals] >= C.MIN_PROBE_POS]
        sres_vals, n_sres_pass, n_g5 = [], 0, 0
        scored = []                                   # per-edge probe results, with ids
        with torch.enable_grad():
            for cl in child_locals.tolist():
                gc = cs + cl
                probe = train_probe(
                    resid, feat_mask(gc), seed=gc,
                    neg_ratio=C.SRES_NEG_RATIO, max_tokens=C.SRES_MAX_PROBE_TOKENS,
                    min_neg=C.SRES_MIN_NEG, steps=C.SRES_STEPS, lr=C.SRES_LR,
                )
                if probe is None:
                    continue
                with torch.no_grad():
                    corr = probe @ W_dec.T
                    for pl in torch.nonzero(shortlist[:, cl]).flatten().tolist():
                        ok, detail = sres_rank_check(corr, ps + pl, gc, C.SRES_RANK_TOP_K)
                        n_sres_pass += int(ok)
                        sres_vals.append(detail["s_res"])
                        scored.append({"parent": ps + pl, "child": gc,
                                       "s_res": float(detail["s_res"]), "pass": bool(ok)})
                        if bool(g4[pl, cl]) and ok:
                            n_g5 += 1

        out_pairs[key] = {
            "n_cand": int(m1.sum()),
            "median_parent_rate": float(fp_rate_e.median()) if pi.numel() else None,
            "median_pmi": float(pmi_e.median()) if pi.numel() else None,
            "frac_surv_lt_05_testable": float((surv_valid < 0.5).double().mean()) if surv_valid.numel() else None,
            "frac_recon_pass": float(rec["passes"][pi, ci].double().mean()) if pi.numel() else None,
            "frac_neg_either_gain": float(((pg_e < 0) | (cg_e < 0)).double().mean()) if pi.numel() else 0.0,
            "sres_n_scored": len(sres_vals),
            "sres_n_pass": n_sres_pass,
            "sres_frac_pass": n_sres_pass / len(sres_vals) if sres_vals else 0.0,
            "median_sres": float(np.median(sres_vals)) if sres_vals else None,
            "five_gate_funnel": [int(m1.sum()), int(g2.sum()), int(g3.sum()), int(g4.sum()), int(n_g5)],
            # per-edge values, split off into their own file by main()
            "edges": {"parent": (ps + pi).tolist(), "child": (cs + ci).tolist(),
                      "parent_rate": fp_rate_e.tolist(), "pmi": pmi_e.tolist()},
            "scored": scored,
        }
        del cofire[(p, c)]

    return {
        "total_tokens": N,
        "L0": float(fire_count.sum() / N),
        "FVE": 1.0 - total_sq_err / total_var,
        "pairs": out_pairs,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stats", type=Path, required=True, help="Path to layer_12/exp0_stats.pt")
    ap.add_argument("--shard", type=Path, required=True, help="Path to layer_12/token_cache/shard_0000.pt")
    ap.add_argument("--sae-weights", type=Path, required=True, help="Path to sae_weights.safetensors")
    ap.add_argument("--tokenizer", type=str, default="google/gemma-2-2b", help="HF tokenizer ID or local path")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs/gemma-2-2b/layer_12/sparsity_sweep_l0_91_40_20.json")
    ap.add_argument("--per-edge-out", type=Path,
                    default=ROOT / "outputs/gemma-2-2b/layer_12/sparsity_sweep_per_edge.json",
                    help="per-edge values (ids, parent rate, PMI, S_res) for every regime and pair")
    ap.add_argument("--regimes", nargs="+", default=["jumprelu_L0_91", "calibrated_L0_40", "calibrated_L0_20"],
                    choices=["jumprelu_L0_91", "calibrated_L0_40", "calibrated_L0_20"],
                    help="which thresholds to evaluate (default: all three)")
    args = ap.parse_args()

    from datasets import load_dataset
    from transformers import AutoTokenizer

    st_ref = torch.load(args.stats, map_location="cpu", weights_only=False)
    sh = torch.load(args.shard, map_location="cpu", weights_only=False)
    resid = sh["resid"].float()
    N = int(st_ref["total_tokens"])

    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    ds = load_dataset("NeelNanda/pile-10k", split="train[:400]")
    seqs = []
    for t in ds["text"]:
        if isinstance(t, str) and t.strip():
            ids = ([tok.bos_token_id] + tok.encode(t, add_special_tokens=False))[: C.CONTEXT_SIZE]
            if len(ids) > 1:
                seqs.append(torch.tensor(ids[1:], dtype=torch.long))
    tok_ids = torch.cat(seqs, dim=0)
    assert tok_ids.numel() == N, f"Token count mismatch: {tok_ids.numel()} vs {N}"
    tok_bucket = st_ref["buckets"][tok_ids]

    w = load_file(str(args.sae_weights))
    W_enc, b_enc, W_dec, b_dec, thr_saved = w["W_enc"], w["b_enc"], w["W_dec"], w["b_dec"], w["threshold"]

    thr_k40 = global_topk_threshold(resid, W_enc, b_enc, b_dec, k_target=40)
    thr_k20 = global_topk_threshold(resid, W_enc, b_enc, b_dec, k_target=20)

    thresholds = {"jumprelu_L0_91": thr_saved, "calibrated_L0_40": thr_k40, "calibrated_L0_20": thr_k20}
    out = {"thr_exported": float(thr_saved[0]), "thr_k40": thr_k40, "thr_k20": thr_k20}
    for regime in args.regimes:
        out[regime] = evaluate_threshold_regime(resid, tok_bucket, W_enc, b_enc, W_dec, b_dec,
                                                thresholds[regime])
    per_edge = {}
    for regime in args.regimes:
        per_edge[regime] = {}
        for key, v in out[regime]["pairs"].items():
            per_edge[regime][key] = {"candidates": v.pop("edges"), "scored": v.pop("scored")}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2))
    args.per_edge_out.write_text(json.dumps(per_edge))
    print(f"Wrote {args.out}")
    print(f"Wrote {args.per_edge_out}")


if __name__ == "__main__":
    main()
