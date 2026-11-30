#!/usr/bin/env python3
"""Matched comparison on PCFG: Matryoshka against T-SAE with the same blocks.

On the 12 PCFG runs of the paper (formatting sweep, layer 2), both a Matryoshka SAE and a
T-SAE were trained with the same 8 blocks of 224 latents, the same k (32) and the same
dictionary size (1,792). The only difference is the T-SAE's temporal contrastive loss. The
checkpoints are in the team's Hugging Face dataset soar-eleuther-i6-hierarchy/pcfg-experiments.

For each run this downloads the run files, grades both SAEs with the parent repository's
adapter (adapters/from_pcfg.py) and this repo's pipeline, exactly as the paper's PCFG numbers
(layer 2, 2,000 windows of 512 tokens), then deletes the large files. The adapter always reads
sae/matryoshka_hook_resid_post_L2, so the T-SAE is graded through a separate folder view whose
`sae/matryoshka_hook_resid_post_L2` points at the T-SAE checkpoint.

    python3 -m validation.pcfg_matched_tsae

Intermediate files go under <EXTRA_RUNS_DIR>/pcfg-matched/. Writes
outputs/pcfg-matryoshka/matched_tsae_comparison.{json,md}.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from validation.compare_long_context import summarize  # noqa: E402
from validation.extra_runs_paths import METRICS, PAPER_OUT, PARENT_REPO, RUNS_DIR  # noqa: E402

WORK = RUNS_DIR / "pcfg-matched"
HF = WORK / "hf_download"
OUT = WORK / "runs"
VIEWS = WORK / "views"
LOGS = WORK / "logs"
SUMMARY = PAPER_OUT / "pcfg-matryoshka" / "matched_tsae_comparison"
DEVICE = os.environ.get("DEVICE", "mps")
RUNS = {  # the paper's 12 runs: name -> folder in the Hugging Face dataset
    "fmt_0000_s0": "c325cc965ffa", "fmt_0000_s1": "c325cc965ffa-s1", "fmt_0000_s2": "c325cc965ffa-s2",
    "fmt_1667_s0": "3915659d6f6c", "fmt_1667_s1": "3915659d6f6c-s1", "fmt_1667_s2": "3915659d6f6c-s2",
    "fmt_2308_s0": "f98ccd6c7355", "fmt_2308_s1": "f98ccd6c7355-s1", "fmt_2308_s2": "f98ccd6c7355-s2",
    "fmt_2400_s0": "f6edabf8ccde", "fmt_2400_s1": "f6edabf8ccde-s1", "fmt_2400_s2": "f6edabf8ccde-s2",
}
ARCHS = ("matryoshka", "tsae")
ENV = os.environ | {"EXP0_OUT": str(OUT), "TRANSFORMERLENS_ALLOW_MPS": "1", "PYTHONPATH": str(METRICS)}


def download(folder: str) -> Path:
    from huggingface_hub import hf_hub_download
    files = ["manifest.json", "model.pt", "corpus.bin"]
    for a in ARCHS:
        files += [f"sae/{a}_hook_resid_post_L2/cfg.json", f"sae/{a}_hook_resid_post_L2/sae_weights.safetensors"]
    for f in files:
        hf_hub_download("soar-eleuther-i6-hierarchy/pcfg-experiments", f"formatting_sweep/{folder}/{f}",
                        repo_type="dataset", local_dir=str(HF))
    return HF / "formatting_sweep" / folder


def view(run_dir: Path, arch: str) -> Path:
    """A folder that looks like the run, with sae/matryoshka_hook_resid_post_L2 -> this arch's SAE."""
    v = VIEWS / arch / run_dir.name
    if v.exists():
        shutil.rmtree(v)
    (v / "sae").mkdir(parents=True)
    for f in ("manifest.json", "model.pt", "corpus.bin"):
        (v / f).symlink_to(run_dir / f)
    (v / "sae" / "matryoshka_hook_resid_post_L2").symlink_to(run_dir / "sae" / f"{arch}_hook_resid_post_L2")
    return v


def grade(name: str, run_dir: Path, arch: str) -> None:
    rel = f"pcfg-{arch}/{name}"
    out = OUT / rel
    if (out / "second_pass.json").exists():
        return
    out.mkdir(parents=True, exist_ok=True)
    v = view(run_dir, arch)
    with open(LOGS / f"pcfg_{arch}_{name}.log", "w") as log:
        subprocess.run([sys.executable, str(PARENT_REPO / "adapters" / "from_pcfg.py"), "--run-dir", str(v),
                        "--layer", "2", "--docs", "2000", "--device", DEVICE, "--out", str(out / "exp0_stats.pt")],
                       env=ENV, cwd=METRICS, stdout=log, stderr=subprocess.STDOUT, check=True)
        env = ENV | {"EXP0_RUN": rel}
        subprocess.run([sys.executable, "run_metrics.py"], env=env, cwd=METRICS, stdout=log,
                       stderr=subprocess.STDOUT, check=True)
        subprocess.run([sys.executable, "run_token_metrics.py", "--pairs", "0->1", "--device", DEVICE], env=env,
                       cwd=METRICS, stdout=log, stderr=subprocess.STDOUT, check=True)
    shutil.rmtree(out / "token_cache", ignore_errors=True)


def summarize_all() -> None:
    res = {}
    for name in RUNS:
        res[name] = {a: summarize(OUT / f"pcfg-{a}" / name) for a in ARCHS}
    SUMMARY.with_suffix(".json").write_text(json.dumps(res, indent=2))
    lines = ["| run | Matryoshka cand. | Matryoshka valid | T-SAE cand. | T-SAE valid | Matr. median S_res | T-SAE median S_res |",
             "|---|---|---|---|---|---|---|"]
    for n, r in res.items():
        m, t = r["matryoshka"], r["tsae"]
        if not (m and t):
            continue
        lines.append(f"| {n} | {m['candidates']} | {m['funnel_counts_5_stages'][-1]} ({m['valid_share']:.3f}) | "
                     f"{t['candidates']} | {t['funnel_counts_5_stages'][-1]} ({t['valid_share']:.3f}) | "
                     f"{m['median_sres_probe_scored']:.3f} | {t['median_sres_probe_scored']:.3f} |")
    SUMMARY.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    LOGS.mkdir(parents=True, exist_ok=True)
    for name, folder in RUNS.items():
        if all((OUT / f"pcfg-{a}" / name / "second_pass.json").exists() for a in ARCHS):
            continue
        run_dir = download(folder)
        for a in ARCHS:
            grade(name, run_dir, a)
        (run_dir / "corpus.bin").unlink(missing_ok=True)        # 400 MB each; reports are kept
        print(f"{name}: done", flush=True)
    summarize_all()


if __name__ == "__main__":
    main()
