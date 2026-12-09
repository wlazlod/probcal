"""Venn–Abers calibrators: inductive (IVAP) and cross (CVAP).

Theory, validity guarantee scope, and the scalarization caveat:
``docs/concepts/methods-distribution-free.md``. The guarantee attaches to the
interval returned by :meth:`VennAbersCalibrator.predict_interval`; the scalar
from ``predict_proba`` is the log-loss-minimax merger and is not itself covered
by the validity theorem.

References
----------
Vovk & Petej (2014) — full record in the documentation.
"""

import numpy as np

from ._registry import register
from ._results import Interpretation
from ._steps import aggregate_ties
from ._validation import cv_splits, validate_scores
from .base import BaseCalibrator

_CSD_RTOL = 1e-4  # largest tolerated rounding effect of the cumulative sums on a fitted value


def _csd_rounding_bound(w: np.ndarray, wy: np.ndarray, c: np.ndarray, z: np.ndarray) -> float:
    """Upper bound on the relative rounding error of any range sum the sweep uses.

    The sweep reads every weight and ``w * y`` only through differences of the
    cumulative sums ``c`` and ``z``; the fitted values are ratios
    ``(z[j] - z[i] + dy) / (c[j] - c[i] + 1)`` of such range sums, so their error
    is at most the largest ``sum(err_k) / (1 + sum(w_k))`` over a range, where
    ``err_k`` is how far the cumulative sums' step at point k is from ``w_k``
    (resp. ``w_k * y_k``). Two upper bounds on that maximum: ``max(err_k / w_k)``
    (mediant inequality) and ``sum(err_k / (1 + w_k))``. The second covers a tiny
    weight absorbed by the sum (``w = [1e8, 1e-9, ...]``: bound ~1e-9); neither is
    small when a huge weight absorbs ordinary ones (``w = [1e16, 1, 1, 1]``).
    """
    err = np.abs(np.diff(c) - w) + np.abs(np.diff(z) - wy)
    return float(min(np.max(err / w), np.sum(err / (1.0 + w))))


def _csd_sweep(c: np.ndarray, z: np.ndarray, dy: float) -> np.ndarray:
    """Fitted value of a unit-weight query labeled ``dy`` inserted at every
    position k = 0..n (Vovk & Petej 2014 precomputation, weighted CSD).

    With ``c`` the cumulative weights and ``z`` the cumulative ``w * y`` (both of
    length n+1 with a leading zero), the isotonic fit at the inserted query is
    ``max_{i<=k} min_{j>=k} (z[j] - z[i] + dy) / (c[j] - c[i] + 1)``. Shifting the
    prefix points by ``(-1, -dy)`` turns that into the slope of the bridge between
    the lower hull of the shifted prefix and the lower hull of the suffix, so one
    left-to-right sweep with incremental hull maintenance yields every position.

    Two slopes recur: the within-chain slope ``(z[j] - z[i]) / (c[j] - c[i])``
    (shift-free) and the cross-chain bridge ``(z[j] - z[i] + dy) /
    (c[j] - c[i] + 1)``. Both are written out inline over Python lists rather than
    through helpers over ``c``/``z``: the arithmetic is identical (bit for bit),
    but the sweep runs ~6x faster at n = 100,000.
    """
    start = np.concatenate([[True], c[1:] != c[:-1]])
    if not start.all():
        # A weight absorbed by the cumulative sum (c does not advance) makes a
        # zero-width step. Such a point merges into its predecessor: the sweep
        # runs on the last index of each run of equal ``c``, and every position
        # in a run takes its run's value. The caller has checked that absorbed
        # weights are negligible (``_csd_rounding_bound``).
        keep = np.concatenate([start[1:], [True]])
        return _csd_sweep(c[keep], z[keep], dy)[np.cumsum(start) - 1]
    cl = c.tolist()
    zl = z.tolist()
    n = len(cl) - 1

    # Suffix lower hull A_k..A_n, built right to left; top = leftmost alive. Each
    # push journals the points it hides so they can be resurfaced in O(1) later.
    hr = [n]
    journal: list[list[int]] = [[] for _ in range(n)]
    for k in range(n - 1, -1, -1):
        popped: list[int] = []
        while len(hr) >= 2:
            j1, j2 = hr[-1], hr[-2]
            if (zl[j1] - zl[k]) / (cl[j1] - cl[k]) < (zl[j2] - zl[j1]) / (cl[j2] - cl[j1]):
                break
            popped.append(hr.pop())
        journal[k] = popped
        hr.append(k)

    out = np.empty(n + 1)
    hl = [0]  # prefix hull of L_0..L_k; top = rightmost
    for k in range(n + 1):
        a = len(hl) - 1
        b = len(hr) - 1
        while True:  # walk both hull tops down to the bridge's tangent points
            i0, j0 = hl[a], hr[b]
            br = (zl[j0] - zl[i0] + dy) / (cl[j0] - cl[i0] + 1.0)
            if a > 0:
                im = hl[a - 1]
                if (zl[i0] - zl[im]) / (cl[i0] - cl[im]) >= br:
                    a -= 1
                    continue
            if b > 0:
                jm = hr[b - 1]
                if br >= (zl[jm] - zl[j0]) / (cl[jm] - cl[j0]):
                    b -= 1
                    continue
            break
        out[k] = br
        if k < n:
            hr.pop()  # A_k is always the current hull top
            hr.extend(reversed(journal[k]))  # resurface what A_k had hidden
            i = k + 1
            while len(hl) >= 2:
                i1, i2 = hl[-1], hl[-2]
                if (zl[i1] - zl[i2]) / (cl[i1] - cl[i2]) < (zl[i] - zl[i1]) / (cl[i] - cl[i1]):
                    break
                hl.pop()
            hl.append(i)
    return out


def _scalarize(p0: np.ndarray, p1: np.ndarray) -> np.ndarray:
    """Log-loss-minimax merge ``p1 / (1 - p0 + p1)`` of a Venn-Abers interval."""
    return p1 / (1.0 - p0 + p1)


@register
class VennAbersCalibrator(BaseCalibrator):
    """Inductive Venn–Abers predictor (IVAP).

    For a query score, two isotonic fits on the calibration set augmented
    with the query labeled 0 (resp. 1) yield the interval ``[p0, p1]``;
    ``predict_proba`` scalarizes it as ``p1 / (1 - p0 + p1)``.

    Both fits are precomputed at fit time by the Vovk & Petej (2014) cumulative-
    sum-diagram sweep, so prediction is a ``searchsorted`` gather rather than a
    pair of PAVA refits per unique query score.

    Tied calibration scores are pooled into one point (weights summed), as
    isotonic regression requires, and a query whose score equals a calibration
    score joins that point; the output therefore does not depend on row
    order. A query labeled 1 (resp. 0) strictly between two calibration scores
    has the same fitted value as when merged into the next (resp. previous)
    point, so the two tables are read at ``searchsorted`` ``"left"`` (``F1_``)
    and ``"right"`` (``F0_``).

    Attributes
    ----------
    scores_ : numpy.ndarray of shape (m,)
        Distinct calibration scores, sorted.
    F0_, F1_ : numpy.ndarray of shape (m + 1,)
        Fitted probabilities for a unit-weight query labeled 0 (resp. 1)
        inserted at each of the m+1 gaps between the distinct calibration
        scores. Both are non-decreasing, and ``F0_ <= F1_`` elementwise.
    ties_pooled_ : bool
        ``True`` for every fit. ``False`` only for a payload re-saved by
        probcal 0.3.4/0.3.5 from an older fit (stored tables, unpooled
        lookup).

    Notes
    -----
    With non-unit sample weights the query still enters at weight 1, which is the
    natural generalization but sits outside the validity theorem as proved; see
    the scope note in ``docs/concepts/methods-distribution-free.md``.
    """

    _STATE_ATTRS = ("scores_", "F0_", "F1_", "ties_pooled_")  # O(m) by design, documented

    def _fit(self, s: np.ndarray, y: np.ndarray, w: np.ndarray) -> None:
        s_u, y_u, w_u = aggregate_ties(s, y, w)
        self.scores_ = s_u
        self.ties_pooled_ = True
        c = np.concatenate([[0.0], np.cumsum(w_u)])
        z = np.concatenate([[0.0], np.cumsum(w_u * y_u)])
        bound = _csd_rounding_bound(w_u, w_u * y_u, c, z)
        if bound > _CSD_RTOL:
            raise ValueError(
                "sample_weight ratio exceeds float64 precision for Venn-Abers: rounding in the "
                f"cumulative weight sums could move fitted values by up to {bound:.2g} "
                f"(tolerance {_CSD_RTOL:g}); rescale or clip the extreme weights"
            )
        self.F0_ = _csd_sweep(c, z, 0.0)
        self.F1_ = _csd_sweep(c, z, 1.0)

    def _interval(self, arr: np.ndarray) -> np.ndarray:
        idx1 = np.searchsorted(self.scores_, arr, side="left")
        idx0 = np.searchsorted(self.scores_, arr, side="right") if self.ties_pooled_ else idx1
        return np.column_stack([self.F0_[idx0], self.F1_[idx1]])

    def predict_interval(self, s: object) -> np.ndarray:
        """Venn–Abers intervals ``[p0, p1]`` for new scores.

        Parameters
        ----------
        s : array_like
            Raw scores/probabilities in ``[0, 1]``.

        Returns
        -------
        numpy.ndarray of shape (n, 2)
            Columns ``p0`` (lower) and ``p1`` (upper). The distribution-free
            validity guarantee attaches to this pair, not to the scalarized
            ``predict_proba`` output.
        """
        self._check_fitted()
        return self._interval(validate_scores(s))

    @property
    def complexity_rank(self) -> float:
        """Parsimony rank 60.0: a distribution-free interval predictor."""
        return 60.0

    def _predict(self, s: np.ndarray) -> np.ndarray:
        intervals = self._interval(s)
        return _scalarize(intervals[:, 0], intervals[:, 1])

    def interpret(self) -> Interpretation:
        """Report interval widths over the calibration scores — where to trust the map."""
        self._check_fitted()
        intervals = self._interval(self.scores_)
        widths = intervals[:, 1] - intervals[:, 0]
        mean_w, max_w = float(widths.mean()), float(widths.max())
        return self._interpretation(
            {"mean_width": mean_w, "max_width": max_w},
            [
                f"mean Venn–Abers interval width {mean_w:.4f}, maximum {max_w:.4f} over the "
                "distinct calibration scores: width is per-score calibration uncertainty",
                "the validity guarantee holds for the interval [p0, p1] from "
                "predict_interval(); the scalar from predict_proba() is the log-loss-minimax "
                "merger p1/(1-p0+p1) and is not itself covered by the guarantee",
            ],
        )


@register
class CrossVennAbersCalibrator(BaseCalibrator):
    """Cross Venn–Abers predictor (CVAP): fold-wise IVAPs, geometric-mean merge.

    Splits the calibration data into ``cv`` stratified folds; each fold's
    IVAP is fitted on the remaining folds. The scalar output merges the
    fold-wise pairs by the log-loss rule of Vovk & Petej:
    ``GM(p1) / (GM(1 - p0) + GM(p1))``. ``predict_interval`` returns the
    conservative envelope ``[min_k p0_k, max_k p1_k]`` (a probcal design
    choice — the paper defines only the scalar merge).

    Parameters
    ----------
    cv : int
        Number of stratified folds; an integer ``>= 2``.
    random_state : int
        Seed for the fold assignment.

    Attributes
    ----------
    ivaps_ : list of VennAbersCalibrator
        One fitted IVAP per fold, each trained on the other ``cv - 1`` folds.

    References
    ----------
    Vovk & Petej (2014).
    """

    _STATE_ATTRS = ("ivaps_",)

    def __init__(self, cv: int = 5, random_state: int = 42) -> None:
        self.cv = cv
        self.random_state = random_state

    def _fit(self, s: np.ndarray, y: np.ndarray, w: np.ndarray) -> None:
        self.ivaps_: list[VennAbersCalibrator] = [
            VennAbersCalibrator().fit(s[tr], y[tr], sample_weight=w[tr])
            for tr, _ in cv_splits(self.cv, y, self.random_state)
        ]

    def _fold_pairs(self, s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pairs = np.stack([ivap._interval(s) for ivap in self.ivaps_])  # (K, n, 2)
        return pairs[:, :, 0], pairs[:, :, 1]

    @property
    def complexity_rank(self) -> float:
        """Parsimony rank 60.0: same tier as IVAP, folded across cv splits."""
        return 60.0

    def _predict(self, s: np.ndarray) -> np.ndarray:
        p0, p1 = self._fold_pairs(s)
        gm_p1 = np.exp(np.mean(np.log(np.clip(p1, 1e-300, None)), axis=0))
        gm_1mp0 = np.exp(np.mean(np.log(np.clip(1.0 - p0, 1e-300, None)), axis=0))
        return gm_p1 / (gm_1mp0 + gm_p1)

    def predict_interval(self, s: object) -> np.ndarray:
        """Conservative fold envelope ``[min_k p0_k, max_k p1_k]`` for new scores.

        Parameters
        ----------
        s : array_like
            Raw scores/probabilities in ``[0, 1]``.

        Returns
        -------
        numpy.ndarray of shape (n, 2)
            Columns ``p0`` (lower) and ``p1`` (upper): the envelope across
            fold-wise IVAP intervals (a probcal design choice — the paper
            defines only the scalar merge, not an interval for CVAP).
        """
        self._check_fitted()
        p0, p1 = self._fold_pairs(validate_scores(s))
        return np.column_stack([p0.min(axis=0), p1.max(axis=0)])

    def interpret(self) -> Interpretation:
        """Report fold count and envelope widths over a probe grid."""
        self._check_fitted()
        probe = np.linspace(0.01, 0.99, 99)
        env = self.predict_interval(probe)
        widths = env[:, 1] - env[:, 0]
        return self._interpretation(
            {"cv": float(self.cv), "mean_envelope_width": float(widths.mean())},
            [
                f"{self.cv} stratified folds, one IVAP per fold; scalar output is the "
                "geometric-mean merge GM(p1)/(GM(1-p0)+GM(p1))",
                "predict_interval() returns the conservative fold envelope "
                "[min p0, max p1]; per-fold IVAP intervals carry the validity guarantee",
            ],
        )
