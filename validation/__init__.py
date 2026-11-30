"""
Hierarchy-metric calibration harness.

`metrics/__init__.py` promises the five metrics are pure functions over cached
tensors so "the same code runs on the synthetic ground-truth toy in validation/
and the real gemma-2-2b caches". This package IS that toy:

  - `synthetic_toy_world.py`      builds a small SAE-like world with a KNOWN parent-child
                        tree plus three injected pathologies, and emits exactly
                        the cached statistics `analyse_pair` consumes.
  - `calibrate_on_synthetic_toy.py`
                        runs the five production metrics (same thresholds as
                        config.py) on the toy, checks each catches the pathology
                        it is meant to, and ranks them.

One more tier of the same argument lives here: `calibrate_on_trained_toy.py`
(Tier 2, the toy passed through a real training run).
Tier 3 is the PCFG SAE and has no script here: it is not scored against a known
answer, so it runs the ordinary pipeline over statistics built by
`adapters/from_pcfg.py` in the umbrella repo.

Run:
    cd metrics
    python3 validation/calibrate_on_synthetic_toy.py   # prints scorecard, writes report
    pytest validation/                              # if pytest is installed
"""
