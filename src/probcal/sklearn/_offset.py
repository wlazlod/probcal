"""SklearnOffset: a LogitOffset as an sklearn transformer over a probability column."""

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from .._validation import validate_choice
from ..offset import LogitOffset
from ._base import (
    DelegatedJsonMixin,
    check_sample_weight,
    drop_zero_weight,
    score_column,
    xfail_tags,
)
from ._compat import validate_X


class SklearnOffset(DelegatedJsonMixin, TransformerMixin, BaseEstimator):
    """A logit offset over a probability column, sklearn-style.

    Wraps :class:`~probcal.offset.LogitOffset` as an sklearn transformer
    whose ``X`` is the probability itself — shape ``(n,)``, ``(n, 1)``, or
    a two-column ``predict_proba``-style matrix — so it can end (or sit
    inside) a ``Pipeline`` right after a :class:`~probcal.sklearn.SklearnCalibrator`
    step. The offset is deliberately a *separate* pipeline step rather than
    a parameter folded into the calibrator: it keeps the central-tendency
    re-anchoring inspectable and swappable on its own, exactly as
    :class:`~probcal.chain.Chain` keeps it a separate stage. No ``y`` is
    consumed (``LogitOffset`` ignores it), so there is no orientation
    check to run — the column-1 convention for two-column input is
    documented (``guide/sklearn.md``), not checked. The JSON surface
    (``to_dict``, ``to_json``, ``fingerprint``) is delegated to ``offset_``
    and loads back as a :class:`~probcal.offset.LogitOffset`.

    Parameters
    ----------
    delta : float or None
        Mode A: the log-odds shift to apply directly. Mutually exclusive
        with ``target_mean``.
    target_mean : float or None
        Mode B: the desired post-shift portfolio mean probability,
        solved by bisection. Mutually exclusive with ``delta``.
    positive_column : int, keyword-only
        Which column of a two-column probability matrix holds ``P(y=1)`` —
        ``0`` or ``1`` (default ``1``, matching ``predict_proba`` output).
        Ignored for single-column input.

    Attributes
    ----------
    offset_ : LogitOffset
        The fitted inner offset.
    n_features_in_ : int
        1 or 2, depending on the ``X`` shape seen at fit; enforced at
        predict/transform time.
    """

    def __init__(
        self,
        delta: float | None = None,
        target_mean: float | None = None,
        *,
        positive_column: int = 1,
    ) -> None:
        self.delta = delta
        self.target_mean = target_mean
        self.positive_column = positive_column

    # ------------------------------------------------------------------ helpers

    def _probs(self, X: np.ndarray) -> np.ndarray:
        return score_column(
            X,
            self.positive_column,
            logit_input=False,
            error=(
                "SklearnOffset takes one probability column or a two-column "
                f"probability matrix, got {X.shape[1]} columns"
            ),
        )

    # ------------------------------------------------------------------ estimator API

    def fit(self, X: object, y: object = None, sample_weight: object = None) -> "SklearnOffset":
        """Fit the wrapped offset on the probability column.

        Parameters
        ----------
        X : array_like of shape (n,), (n, 1), or (n, 2)
            Probabilities, or a two-column probability matrix.
        y : array_like or None
            Ignored; accepted for pipeline/estimator compatibility.
        sample_weight : array_like or None
            Non-negative observation weights; zero-weight rows are excluded
            (sklearn semantics), a negative weight raises.

        Returns
        -------
        SklearnOffset
            The fitted adapter.

        Raises
        ------
        ValueError
            If ``X``'s column count is unsupported, ``positive_column``
            is invalid, or a weight is negative.
        """
        validate_choice("positive_column", self.positive_column, (0, 1))
        X_arr = validate_X(self, X, reset=True, allow_1d=True)
        sw, (p,) = drop_zero_weight(check_sample_weight(sample_weight, X_arr), self._probs(X_arr))
        self.offset_ = LogitOffset(delta=self.delta, target_mean=self.target_mean)
        self.offset_.fit(p, sample_weight=sw, y=y)
        return self

    def predict_proba(self, X: object) -> np.ndarray:
        """``(n, 2)`` matrix ``[1 - p_shifted, p_shifted]``."""
        check_is_fitted(self, "offset_")
        X_arr = validate_X(self, X, allow_1d=True)
        p = self.offset_.transform(self._probs(X_arr))
        return np.column_stack([1.0 - p, p])

    def transform(self, X: object) -> np.ndarray:
        """Positive-class probability column ``(n, 1)`` — lets the adapter end a Pipeline."""
        return self.predict_proba(X)[:, [1]]

    def _fitted_inner(self) -> LogitOffset:
        check_is_fitted(self, "offset_")
        return self.offset_

    # ------------------------------------------------------------------ tags

    # sklearn >= 1.6 refuses an estimator defining ``_more_tags`` without
    # ``__sklearn_tags__``, so the override must exist even though it adds
    # nothing to the inherited tags.
    def __sklearn_tags__(self):
        return super().__sklearn_tags__()

    def _more_tags(self) -> dict[str, object]:  # sklearn < 1.6
        return xfail_tags(self)
