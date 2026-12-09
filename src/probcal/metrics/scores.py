"""Proper scoring rules: log loss, Brier score, and their decompositions.

Theory, formulas, and pathologies: ``docs/concepts/metrics.md``.
"""

from dataclasses import dataclass

import numpy as np

from .._math import bern_loglik, loess
from .._results import _ResultBase
from .._validation import EPS, validate_ypw
from ._binstats import bin_stats


def log_loss(y: object, p: object, *, sample_weight: object = None) -> float:
    """Weighted mean negative log-likelihood.

    Strictly proper; the default selection criterion.

    Parameters
    ----------
    y : array_like
        Binary outcomes in ``{0, 1}``.
    p : array_like
        Predicted probabilities in ``[0, 1]``.
    sample_weight : array_like or None, keyword-only
        Optional positive weights, same length as ``y``.

    Returns
    -------
    float
        Weighted mean negative log-likelihood.
    """
    return _mean_log_loss(*validate_ypw(y, p, sample_weight))


def _mean_log_loss(y: np.ndarray, q: np.ndarray, w: np.ndarray) -> float:
    """Weighted mean negative log-likelihood on validated arrays (``q`` clipped)."""
    return -bern_loglik(y, q, w) / float(np.sum(w))


def _mean_brier(y: np.ndarray, q: np.ndarray, w: np.ndarray) -> float:
    """Weighted mean squared error on validated arrays."""
    return float(np.average((q - y) ** 2, weights=w))


def brier_score(y: object, p: object, *, sample_weight: object = None) -> float:
    """Weighted mean squared error of the probability forecast (strictly proper).

    Parameters
    ----------
    y : array_like
        Binary outcomes in ``{0, 1}``.
    p : array_like
        Predicted probabilities in ``[0, 1]``.
    sample_weight : array_like or None, keyword-only
        Optional positive weights, same length as ``y``.

    Returns
    -------
    float
        Weighted mean squared error.
    """
    return _mean_brier(*validate_ypw(y, p, sample_weight))


def brier_skill_score(y: object, p: object, *, sample_weight: object = None) -> float:
    """Brier skill score vs the climatology forecast ``p = mean(y)``.

    Positive values beat the base rate; 0 equals it.

    Parameters
    ----------
    y : array_like
        Binary outcomes in ``{0, 1}``.
    p : array_like
        Predicted probabilities in ``[0, 1]``.
    sample_weight : array_like or None, keyword-only
        Optional positive weights, same length as ``y``.

    Returns
    -------
    float
        Skill score relative to the weighted base rate.
    """
    y_arr, p_arr, w = validate_ypw(y, p, sample_weight)
    base = float(np.average(y_arr, weights=w))
    bs_ref = float(np.average((base - y_arr) ** 2, weights=w))
    bs = float(np.average((p_arr - y_arr) ** 2, weights=w))
    return 1.0 - bs / bs_ref


@dataclass(frozen=True)
class MurphyDecomposition(_ResultBase):
    """Binned Murphy (1973) partition of the Brier score.

    ``reliability - resolution + uncertainty`` equals the Brier score exactly
    when predictions are constant within bins; otherwise the identity holds
    up to the within-bin variance of ``p`` (documented binning bias).

    Attributes
    ----------
    reliability : float
        Mean squared gap between within-bin predicted and observed rates.
    resolution : float
        Mean squared gap between within-bin observed rate and the overall base rate.
    uncertainty : float
        Base-rate variance ``y_bar * (1 - y_bar)``.
    """

    reliability: float
    resolution: float
    uncertainty: float


def murphy_decomposition(
    y: object,
    p: object,
    *,
    n_bins: int = 10,
    strategy: str = "mass",
    bias_corrected: bool = False,
    sample_weight: object = None,
) -> MurphyDecomposition:
    """Binned reliability/resolution/uncertainty split of the Brier score.

    ``bias_corrected=True`` subtracts the within-bin variance of the event
    rate from the squared-gap terms (within-bin variance corrections in the
    manner of Ferro & Fricker, 2012); the naive plug-in otherwise. The
    decomposition inherits the binning choice — see the metrics chapter.

    Parameters
    ----------
    y : array_like
        Binary outcomes in ``{0, 1}``.
    p : array_like
        Predicted probabilities in ``[0, 1]``.
    n_bins : int, keyword-only
        Requested number of bins.
    strategy : {"mass", "width"}, keyword-only
        ``"mass"`` (equal-count, default) or ``"width"`` (equal-width over [0, 1]).
    bias_corrected : bool, keyword-only
        If ``True`` (default ``False``), apply the Ferro & Fricker (2012)
        within-bin variance correction to the reliability and resolution terms.
        The variance uses each bin's effective count ``sum_b(w)**2 /
        sum_b(w**2)`` (see ``docs/concepts/metrics.md#sample-weights``; the raw
        count for
        unit weights).
    sample_weight : array_like or None, keyword-only
        Optional positive weights, same length as ``y``.

    Returns
    -------
    MurphyDecomposition
        Reliability, resolution, and uncertainty terms.
    """
    y_arr, p_arr, w = validate_ypw(y, p, sample_weight)
    bs = bin_stats(y_arr, p_arr, w, n_bins, strategy)
    share = bs.w_sum / float(w.sum())
    y_bar = float(np.average(y_arr, weights=w))
    yb = bs.rate
    rel_term = (bs.p_mean - yb) ** 2
    res_term = (yb - y_bar) ** 2
    if bias_corrected:
        rel_term, res_term = bs.debias(rel_term), bs.debias(res_term)
    rel = float(np.sum(share * rel_term))
    res = float(np.sum(share * res_term))
    unc = y_bar * (1.0 - y_bar)
    return MurphyDecomposition(reliability=rel, resolution=res, uncertainty=unc)


@dataclass(frozen=True, eq=False)
class MurphyCurve(_ResultBase):
    """Murphy diagram: mean elementary score of the binary mean functional across thresholds.

    Attributes
    ----------
    thresholds : numpy.ndarray
        Threshold grid :math:`\\theta \\in [0, 1]`.
    score : numpy.ndarray
        Weighted mean elementary score :math:`S_\\theta` at each threshold.
    n : int
        Number of observations.
    """

    thresholds: np.ndarray
    score: np.ndarray
    n: int

    def __repr__(self) -> str:
        return f"MurphyCurve (n={self.n}, {len(self.thresholds)} thresholds)"


def murphy_curve(
    y: object,
    p: object,
    *,
    thresholds: object = 513,
    sample_weight: object = None,
) -> MurphyCurve:
    """Murphy diagram data: mean elementary score of the mean functional across a threshold grid.

    Uses the Ehm, Gneiting, Jordan & Krüger (2016) elementary score for the
    mean functional of a binary outcome,

    ``S_theta(p, y) = theta * 1{p > theta, y = 0} + (1 - theta) * 1{p <= theta, y = 1}``,

    whose weighted mean at each ``theta`` is this curve's ``score``.
    ``2 * integral(S_theta, theta in [0, 1])`` equals the Brier score.
    ``S_theta`` is linear in ``theta`` between consecutive breakpoints
    ``u = sorted(unique(p) | {0, 1})`` and jumps only at them, so the
    midpoint rule over ``u`` reproduces the Brier score to machine
    precision, while sampling at the breakpoints themselves converges only
    as ``n`` grows. Isotonic (PAV) recalibration never increases the score
    at any threshold (Ehm et al., 2016), so comparing the two curves
    diagnoses the value of recalibration. Cost ``O(n log n + T log n)`` for
    ``T`` thresholds.

    Parameters
    ----------
    y, p : array_like
        Outcomes and predicted probabilities.
    thresholds : int or array_like, keyword-only
        Either the number of equally spaced points in ``[0, 1]``
        (``numpy.linspace(0, 1, thresholds)``; default 513, the same
        default resolution used elsewhere in the package for dense grids)
        or an explicit 1-D array of thresholds in ``[0, 1]`` (sorted
        internally).
    sample_weight : array_like or None, keyword-only
        Optional positive weights, same length as ``y``.

    Returns
    -------
    MurphyCurve
        Threshold grid, weighted mean elementary score, and observation
        count.

    Raises
    ------
    ValueError
        If ``thresholds`` is not 1-D, or contains values outside ``[0, 1]``.

    Examples
    --------
    >>> import numpy as np
    >>> from probcal.metrics import murphy_curve
    >>> rng = np.random.default_rng(0)
    >>> p = rng.uniform(0.05, 0.5, 300)
    >>> y = (rng.random(300) < p).astype(float)
    >>> curve = murphy_curve(y, p, thresholds=101)
    >>> curve.score.shape
    (101,)
    """
    y_arr, p_arr, w = validate_ypw(y, p, sample_weight)
    theta = _murphy_thresholds(thresholds)
    return MurphyCurve(thresholds=theta, score=_murphy_score(y_arr, p_arr, w, theta), n=len(y_arr))


def _murphy_thresholds(thresholds: object) -> np.ndarray:
    """Validated, sorted threshold grid of :func:`murphy_curve`."""
    if isinstance(thresholds, (int, np.integer)):
        return np.linspace(0.0, 1.0, int(thresholds))
    theta = np.sort(np.asarray(thresholds, dtype=np.float64))
    if theta.ndim != 1:
        raise ValueError(f"thresholds must be a 1-D array, got shape {theta.shape}")
    if np.any(theta < 0.0) or np.any(theta > 1.0):
        raise ValueError("thresholds must lie in [0, 1]")
    return theta


def _murphy_score(
    y_arr: np.ndarray, p_arr: np.ndarray, w: np.ndarray, theta: np.ndarray
) -> np.ndarray:
    """Weighted mean elementary score at sorted ``theta`` on validated arrays.

    Defined for any resample, including a single-class one.
    """
    # Sort p once; cumulative weighted sums over the y==0/y==1 subsets let
    # searchsorted read off, for every threshold at once, how much weight
    # lies on each side — avoids an O(n * T) mask per threshold.
    order = np.argsort(p_arr, kind="stable")
    p_sorted = p_arr[order]
    is_event = y_arr[order] == 1.0
    w_sorted = w[order]
    cum_w0 = np.concatenate(([0.0], np.cumsum(np.where(is_event, 0.0, w_sorted))))
    cum_w1 = np.concatenate(([0.0], np.cumsum(np.where(is_event, w_sorted, 0.0))))

    idx = np.searchsorted(p_sorted, theta, side="right")
    w0_above = cum_w0[-1] - cum_w0[idx]  # y=0, p > theta
    w1_at_or_below = cum_w1[idx]  # y=1, p <= theta

    return (theta * w0_above + (1.0 - theta) * w1_at_or_below) / w.sum()


@dataclass(frozen=True)
class LogLossDecomposition(_ResultBase):
    """Calibration/refinement split of the log loss via a plug-in
    recalibration curve (LOESS).

    Attributes
    ----------
    calibration : float
        Mean KL divergence between the plug-in and predicted Bernoullis.
    refinement : float
        Mean entropy of the plug-in Bernoulli.
    """

    calibration: float
    refinement: float


def logloss_calibration_refinement(
    y: object,
    p: object,
    *,
    frac: float = 0.75,
    sample_weight: object = None,
) -> LogLossDecomposition:
    """Split the log loss into a calibration (KL) and refinement (entropy) part.

    The conditional event rate ``c(p)`` is estimated by a LOESS smoother of
    the outcome on the prediction; calibration is the mean
    ``KL(Bernoulli(c) || Bernoulli(p))`` and refinement the mean entropy of
    ``Bernoulli(c)``. Only as good as the plug-in estimate of ``c``.

    Parameters
    ----------
    y : array_like
        Binary outcomes in ``{0, 1}``.
    p : array_like
        Predicted probabilities in ``[0, 1]``.
    frac : float, keyword-only
        LOESS smoothing fraction passed through to the recalibration curve.
    sample_weight : array_like or None, keyword-only
        Optional positive weights, same length as ``y``.

    Returns
    -------
    LogLossDecomposition
        Calibration and refinement terms.
    """
    y_arr, p_arr, w = validate_ypw(y, p, sample_weight)
    c = np.clip(loess(p_arr, y_arr, frac=frac), EPS, 1.0 - EPS)
    kl = c * (np.log(c) - np.log(p_arr)) + (1.0 - c) * (np.log1p(-c) - np.log1p(-p_arr))
    ent = -(c * np.log(c) + (1.0 - c) * np.log1p(-c))
    return LogLossDecomposition(
        calibration=float(np.average(kl, weights=w)),
        refinement=float(np.average(ent, weights=w)),
    )
