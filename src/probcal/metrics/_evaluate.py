"""``evaluate``: the metric catalog with seeded bootstrap confidence intervals."""

from collections.abc import Callable, Iterator, Sequence
from typing import overload

import numpy as np

from .._labels import grade_keys
from .._math import percentile_band
from .._results import GroupedMetricReport, MetricReport
from .._validation import validate_nonneg_int, validate_ypw
from .binned import _ece_family, ece_sweep
from .regression import calibration_intercept, calibration_slope
from .scores import brier_score, brier_skill_score, log_loss
from .smooth import _ecce_stats, _ecce_walk, _ici_family, smooth_ece, spiegelhalter_z

_METRIC_CATALOG: tuple[str, ...] = (
    "log_loss",
    "brier",
    "brier_skill",
    "ece",
    "ece_debiased",
    "mce",
    "ece_sweep",
    "smooth_ece",
    "ecce_max",
    "ecce_mean",
    "ici",
    "e50",
    "e90",
    "emax",
    "spiegelhalter_z",
    "spiegelhalter_p",
    "intercept",
    "slope",
)


def _point_metrics(
    y: np.ndarray,
    p: np.ndarray,
    w: np.ndarray,
    names: tuple[str, ...] | None = None,
    *,
    presorted: bool = False,
) -> dict[str, float]:
    """Point estimates for ``names``; ``presorted`` is the bootstrap fast path.

    ``presorted=True`` declares that ``p`` is already sorted ascending, which
    lets the two sort-heavy consumers -- the ICI family's LOESS fit and the
    ECCE walk -- skip their own sorts. It is only ever passed by
    :func:`evaluate`'s replicate loop, which sorts each replicate once; the
    reported *point* estimates always come off the default path. ``ece``,
    ``ece_debiased`` and ``mce`` share one 15-bin binning pass on both paths
    (bit-identical to the public calls); every other metric runs its public
    code path.
    """
    sel = set(_METRIC_CATALOG if names is None else names)
    dispatch: dict[str, Callable[[], float]] = {
        "log_loss": lambda: log_loss(y, p, sample_weight=w),
        "brier": lambda: brier_score(y, p, sample_weight=w),
        "brier_skill": lambda: brier_skill_score(y, p, sample_weight=w),
        "ece_sweep": lambda: ece_sweep(y, p, sample_weight=w),
        "smooth_ece": lambda: smooth_ece(y, p, sample_weight=w),
        "intercept": lambda: calibration_intercept(y, p, sample_weight=w),
        "slope": lambda: calibration_slope(y, p, sample_weight=w),
    }
    out: dict[str, float] = {k: fn() for k, fn in dispatch.items() if k in sel}
    if sel & {"ece", "ece_debiased", "mce"}:  # one shared 15-bin pass
        out |= _ece_family(y, p, w, sel)

    if sel & {"ecce_max", "ecce_mean"}:
        ec = _ecce_stats(_ecce_walk(y, p, w, presorted=presorted))
        out["ecce_max"] = ec.stat_max
        out["ecce_mean"] = ec.stat_mean

    ici_names = sel & {"ici", "e50", "e90", "emax"}
    if ici_names:  # one shared LOESS fit powers the whole ICI family
        out |= _ici_family(y, p, w, ici_names, presorted=presorted)

    if sel & {"spiegelhalter_z", "spiegelhalter_p"}:
        sp = spiegelhalter_z(y, p, sample_weight=w)
        out["spiegelhalter_z"] = sp.z
        out["spiegelhalter_p"] = sp.p_value

    return {k: out[k] for k in _METRIC_CATALOG if k in sel}


@overload
def evaluate(
    y: object,
    p: object,
    *,
    sample_weight: object = None,
    n_boot: int = 1000,
    random_state: int = 42,
    metrics: Sequence[str] | None = None,
    stratify: bool = True,
    by: None = None,
) -> MetricReport: ...


@overload
def evaluate(
    y: object,
    p: object,
    *,
    sample_weight: object = None,
    n_boot: int = 1000,
    random_state: int = 42,
    metrics: Sequence[str] | None = None,
    stratify: bool = True,
    by: object,
) -> GroupedMetricReport: ...


def evaluate(
    y: object,
    p: object,
    *,
    sample_weight: object = None,
    n_boot: int = 1000,
    random_state: int = 42,
    metrics: Sequence[str] | None = None,
    stratify: bool = True,
    by: object = None,
) -> MetricReport | GroupedMetricReport:
    """Full metric report with seeded bootstrap percentile confidence intervals.

    Parameters
    ----------
    y, p : array_like
        Outcomes and predicted probabilities.
    sample_weight : array_like or None
        Positive observation weights (resampled together with the
        observations); see the weight convention in
        ``docs/concepts/metrics.md#sample-weights``.
    n_boot : int
        Case-resampling bootstrap replicates (percentile CIs at 2.5/97.5).
        ``0`` skips the bootstrap: point estimates only, CI bounds ``nan``.
    random_state : int
        RNG seed; results are bit-reproducible given the seed.
    metrics : sequence of str or None
        Subset of catalog names to compute; ``None`` computes the full
        catalog. The report follows catalog order regardless of the order
        given here.
    stratify : bool
        If ``True`` (default), each bootstrap replicate resamples the
        negative and positive classes separately (case resampling within
        strata), preserving the observed class counts exactly — the
        pROC-style default. This conditions the CI on the observed class
        balance: it removes the additional variance a plain i.i.d. bootstrap
        picks up from the replicate-to-replicate event *count* fluctuating,
        and it makes every replicate well-defined (never a single-class
        resample) on rare-event data, at the cost of not propagating
        sampling variance in the event rate itself. ``y`` must already
        contain both classes (checked unconditionally, independent of this
        flag). If ``False``, replicates draw i.i.d. from all ``n`` rows; a
        degenerate (single-class) draw is redrawn up to 100 times before
        raising ``RuntimeError``.
    by : array_like or None, keyword-only
        Optional group labels, one per observation (same length as ``y``).
        ``None`` (default) is the plain report above, unchanged. Otherwise
        rows are grouped by label key (:func:`~probcal._labels.grade_key`:
        ``1`` and ``1.0`` are one group ``"1"``; a string ``"1"`` mixed with
        them raises) and a separate report is computed per group, in the
        order of the keys — group ``i``
        in that order is evaluated with ``random_state + 1000 * i``, a fixed
        offset so results are reproducible independent of the label values
        or how many groups exist — plus a pooled report on the full data
        using ``random_state`` unchanged. Returns a
        :class:`~probcal._results.GroupedMetricReport` instead of a plain
        report. Group-conditional statistical *testing* (formal
        multiplicity-adjusted comparisons across groups) is out of scope
        here; see ``docs/guide/groups.md``.

    Returns
    -------
    MetricReport or GroupedMetricReport
        Point estimates and CI bounds for the requested catalog
        (``by=None``, the default), or a pooled report plus one report per
        group (``by`` given). Note the caveat from the metrics chapter: a
        bootstrap CI around a *biased* estimator (plain ECE) quantifies its
        variance, not its bias.

    Raises
    ------
    ValueError
        If ``metrics`` contains names outside the metric catalog; if
        ``n_boot`` is negative; if ``by`` is given with a length that does
        not match ``y``, or a string ``by`` label shares its key with a non-string one;
        or if a group has only one outcome class (the underlying
        ``"y must contain both classes"`` error, re-raised naming the
        group).
    RuntimeError
        If ``stratify=False`` and 100 consecutive bootstrap draws are all
        single-class.

    Notes
    -----
    Every metric is recomputed ``n_boot`` times; for n > 1e6 reduce
    ``n_boot`` or pass a ``metrics=`` subset (the ICI family's LOESS fit is
    the largest single cost). With ``by`` given, the cost is paid once per
    group plus once for the pooled report. Each replicate is sorted by
    prediction once, and the LOESS fit and the ECCE walk reuse that order;
    the point estimates always come off the unsorted path. The measured cost
    table lives in ``docs/concepts/metrics.md``.

    Examples
    --------
    >>> import numpy as np
    >>> from probcal.metrics import evaluate
    >>> rng = np.random.default_rng(0)
    >>> p = rng.uniform(0.05, 0.5, 300)
    >>> y = (rng.random(300) < p).astype(float)
    >>> segment = np.where(p < 0.2, "low", "high")
    >>> grouped = evaluate(y, p, n_boot=50, metrics=("brier",), by=segment)
    >>> grouped.groups
    ('high', 'low')
    >>> len(grouped.reports) == len(grouped.groups)
    True
    """
    n_boot = validate_nonneg_int(n_boot, "n_boot")
    if by is not None:
        return _evaluate_grouped(
            y,
            p,
            by,
            sample_weight=sample_weight,
            n_boot=n_boot,
            random_state=random_state,
            metrics=metrics,
            stratify=stratify,
        )
    return _evaluate(y, p, sample_weight, n_boot, random_state, metrics, stratify)


def _evaluate(
    y: object,
    p: object,
    sample_weight: object,
    n_boot: int,
    random_state: int,
    metrics: Sequence[str] | None,
    stratify: bool,
) -> MetricReport:
    if metrics is not None:
        unknown = sorted(set(metrics) - set(_METRIC_CATALOG))
        if unknown:
            raise ValueError(
                f"unknown metric names {unknown}; valid names: {list(_METRIC_CATALOG)}"
            )
        names = tuple(k for k in _METRIC_CATALOG if k in set(metrics))
    else:
        names = _METRIC_CATALOG

    y_arr, p_arr, w_arr = validate_ypw(y, p, sample_weight)
    point = _point_metrics(y_arr, p_arr, w_arr, names)
    values = np.array([point[k] for k in names])
    if n_boot == 0:
        nan = np.full(len(names), np.nan)
        return MetricReport(names=names, values=values, ci_low=nan, ci_high=nan.copy())

    draws = _class_draws(np.random.default_rng(random_state), y_arr, n_boot, stratify)
    boot = np.empty((n_boot, len(names)))
    for b, idx in enumerate(draws):
        # One stable sort per replicate, shared by the LOESS fit and the ECCE walk.
        idx = idx[np.argsort(p_arr[idx], kind="stable")]
        pm = _point_metrics(y_arr[idx], p_arr[idx], w_arr[idx], names, presorted=True)
        boot[b] = [pm[k] for k in names]
    ci_low, ci_high = percentile_band(boot, 0.025)
    return MetricReport(names=names, values=values, ci_low=ci_low, ci_high=ci_high)


def _class_draws(
    rng: np.random.Generator, y: np.ndarray, n_boot: int, stratify: bool
) -> Iterator[np.ndarray]:
    """Bootstrap index arrays that always hold both classes.

    ``stratify=True`` concatenates an independent with-replacement draw from
    each class (non-empty: single-class ``y`` is rejected upstream);
    ``stratify=False`` redraws a single-class replicate, up to 100 times in a
    row, then raises ``RuntimeError``.
    """
    strata = (np.flatnonzero(y == 0), np.flatnonzero(y == 1))
    for _ in range(n_boot):
        if stratify:
            yield np.concatenate([s[rng.integers(0, len(s), len(s))] for s in strata])
            continue
        for _attempt in range(100):
            idx = rng.integers(0, len(y), len(y))
            if y[idx].min() != y[idx].max():
                break
        else:
            raise RuntimeError(
                "100 consecutive degenerate (single-class) bootstrap draws; "
                "pass stratify=True or supply more data"
            )
        yield idx


def _group_rows(by: object, n: int) -> tuple[tuple[str, ...], list[np.ndarray]]:
    """Group names and row indices per group, keyed by :func:`~probcal._labels.grade_key`.

    Groups are ordered by key; ``1``, ``1.0`` and ``np.int64(1)`` are one group
    ``"1"``. A string label sharing its key with a non-string one (``"1"`` and
    ``1``) raises rather than silently merging the two.
    """
    keys = grade_keys(by, name="by")
    if len(keys) != n:
        raise ValueError(f"by must have the same length as y ({n}), got {len(keys)}")
    names, inv = np.unique(keys, return_inverse=True)
    if not (isinstance(by, np.ndarray) and by.dtype != object):  # only these can mix types
        is_str = [isinstance(v, str) for v in by]  # type: ignore[attr-defined]
        n_str = np.bincount(inv, weights=is_str, minlength=len(names))
        mixed = (n_str > 0) & (n_str < np.bincount(inv, minlength=len(names)))
        if mixed.any():
            raise ValueError(
                f"by: group {str(names[mixed][0])!r} mixes string and non-string labels; "
                "convert the labels to one type first"
            )
    return tuple(names.tolist()), [np.flatnonzero(inv == j) for j in range(len(names))]


def _evaluate_grouped(
    y: object,
    p: object,
    by: object,
    *,
    sample_weight: object,
    n_boot: int,
    random_state: int,
    metrics: Sequence[str] | None,
    stratify: bool,
) -> GroupedMetricReport:
    """``evaluate(..., by=...)``: a pooled report plus one report per group."""
    y_arr = np.asarray(y)
    groups, rows = _group_rows(by, len(y_arr))
    pooled = _evaluate(y, p, sample_weight, n_boot, random_state, metrics, stratify)

    p_arr = np.asarray(p)
    w_full = None if sample_weight is None else np.asarray(sample_weight)
    reports = []
    for i, (g, r) in enumerate(zip(groups, rows, strict=True)):
        sw = None if w_full is None else w_full[r]
        try:
            rep = _evaluate(
                y_arr[r], p_arr[r], sw, n_boot, random_state + 1000 * i, metrics, stratify
            )
        except ValueError as exc:
            raise ValueError(f"group {g!r}: {exc}") from exc
        reports.append(rep)

    return GroupedMetricReport(
        pooled=pooled,
        groups=groups,
        reports=tuple(reports),
        counts=np.array([len(r) for r in rows]),
    )
