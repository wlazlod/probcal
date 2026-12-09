"""Coverage of ``metrics.evaluate`` bootstrap intervals: plain vs stratified.

Usage: ``uv run python docs/scripts/bootstrap_coverage_sim.py [--fast]``

Setting: ``n = 400`` forecasts ``p ~ Beta(1.2, 12)`` (mean event rate ~9%) and
outcomes ``y ~ Bernoulli(p)``, so the forecasts are calibrated. Each of
``R = 300`` replications draws a fresh sample and computes 95% percentile
intervals with ``evaluate(y, p, n_boot=300, stratify=...)`` for both resampling
schemes. An interval covers when it contains the population value of the
metric: the expected Brier score ``E[p(1-p)]`` and log loss ``E[H(p)]``
(estimated on 4,000,000 draws of ``p``), and calibration intercept 0 and slope 1
(calibrated forecasts). The printed coverage table is quoted in
``docs/concepts/metrics.md`` (bootstrap protocol) and the 0.4.2 changelog.
``--fast`` runs ``R = 30`` as a smoke check. Runtime: about two minutes.
"""

import sys
import warnings

import numpy as np

from probcal.metrics import evaluate

N, A, B = 400, 1.2, 12.0
METRICS = ("log_loss", "brier", "intercept", "slope")


def main(runs: int = 300, n_boot: int = 300, seed: int = 123) -> None:
    rng = np.random.default_rng(seed)
    big = rng.beta(A, B, 4_000_000)
    truth = {
        "log_loss": float(np.mean(-big * np.log(big) - (1 - big) * np.log1p(-big))),
        "brier": float(np.mean(big * (1 - big))),
        "intercept": 0.0,
        "slope": 1.0,
    }
    hits = {s: dict.fromkeys(METRICS, 0) for s in (False, True)}
    widths: dict[bool, dict[str, list[float]]] = {
        s: {k: [] for k in METRICS} for s in (False, True)
    }
    for r in range(runs):
        p = rng.beta(A, B, N)
        y = (rng.random(N) < p).astype(float)
        for s in (False, True):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                rep = evaluate(
                    y, p, n_boot=n_boot, random_state=r, metrics=list(METRICS), stratify=s
                )
            for k, lo, hi in zip(rep.names, rep.ci_low, rep.ci_high, strict=True):
                hits[s][k] += bool(lo <= truth[k] <= hi)
                widths[s][k].append(float(hi - lo))
    print(f"n={N}, p ~ Beta({A}, {B}), R={runs} replications, n_boot={n_boot}, 95% intervals")
    head = ("plain cover", "strat cover", "plain width", "strat width")
    print(f"{'metric':<10} " + " ".join(f"{h:>11}" for h in head))
    for k in METRICS:
        print(
            f"{k:<10} {hits[False][k] / runs:>11.3f} {hits[True][k] / runs:>11.3f} "
            f"{np.mean(widths[False][k]):>11.4f} {np.mean(widths[True][k]):>11.4f}"
        )


if __name__ == "__main__":
    main(runs=30 if "--fast" in sys.argv else 300)
