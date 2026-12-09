"""Input validation: scores, binary targets, weights, CV settings, inverse-map options."""

import functools
import warnings
from collections.abc import Callable
from typing import ParamSpec, TypeVar

import numpy as np

EPS = 1e-12
"""Clipping bound: probabilities are confined to ``[EPS, 1 - EPS]``."""


def validate_scores(s: object, *, name: str = "s", clip: bool = True) -> np.ndarray:
    """Coerce scores/probabilities to a clipped 1-D float64 array.

    A single-column 2-D input of shape ``(n, 1)`` — what an sklearn
    cross-validation loop hands an estimator — is ravelled before the
    checks below. A two-column 2-D input of shape ``(n, 2)`` is accepted
    as a probability-simplex matrix (each row sums to 1 within 1e-6
    absolute tolerance); the positive class column is extracted. This
    convention is shared across scikit-learn, LightGBM, XGBoost, and
    CatBoost predict_proba outputs, and the simplex check ensures that an
    arbitrary two-feature matrix will not be silently accepted as a
    probability estimate. This holds wherever the function is used:
    calibrator ``fit``/``predict_proba`` and the metrics alike. Every
    other 2-D shape is rejected, and :func:`validate_binary_y` stays
    strict.

    Parameters
    ----------
    s : array_like
        Scores in ``[0, 1]``, shape ``(n,)``, ``(n, 1)``, or ``(n, 2)``.
        A ``(n, 2)`` array is treated as a probability matrix from
        ``predict_proba``; each row must sum to 1 within ``1e-6`` absolute
        tolerance, and all entries must lie in ``[0, 1]``. Values at the
        boundaries are clipped to ``[EPS, 1 - EPS]`` so that logits stay
        finite.
    name : str
        Argument name used in error messages.
    clip : bool, keyword-only
        Clip to ``[EPS, 1 - EPS]`` (the default). ``False`` returns the
        values as given, for callers that compare ``p`` against band edges,
        where clipping would move ``0`` and ``1`` across an edge closer than
        ``EPS`` to them.

    Returns
    -------
    numpy.ndarray
        1-D float64 array, clipped to ``[EPS, 1 - EPS]`` unless ``clip=False``
        (then always a fresh copy).

    Raises
    ------
    ValueError
        If the input is neither 1-D nor a single column nor a valid
        two-column simplex, contains non-finite values, or lies outside
        ``[0, 1]``.
    """
    arr = np.asarray(s, dtype=np.float64)
    shape = arr.shape
    if arr.ndim == 2 and arr.shape[1] == 1:
        arr = arr.ravel()
    elif (
        arr.ndim == 2
        and arr.shape[1] == 2
        and bool(np.all(np.isfinite(arr)))
        and bool(np.all(arr >= 0.0))
        and bool(np.all(arr <= 1.0))
        and bool(np.all(np.abs(arr.sum(axis=1) - 1.0) <= 1e-6))
    ):
        arr = arr[:, 1]
    if arr.ndim != 1:
        raise ValueError(
            f"{name}: expected 1-D scores, a single column, or a two-column "
            f"probability matrix (rows summing to 1); got shape {shape}"
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values")
    if np.any(arr < 0.0) or np.any(arr > 1.0):
        raise ValueError(f"{name} must lie in [0, 1]")
    return np.clip(arr, EPS, 1.0 - EPS) if clip else arr.copy()


def validate_binary_y(y: object, *, require_both_classes: bool = True) -> np.ndarray:
    """Coerce a binary target to a 1-D float64 array of 0.0 and 1.0.

    Parameters
    ----------
    y : array_like
        Binary outcomes; accepted values are ``{0, 1}`` (int, float, or bool).
    require_both_classes : bool, keyword-only
        Reject a single-class ``y`` (the default). ``False`` serves the
        low-default functions (Pluto-Tasche, Jeffreys bands), where an
        all-zero ``y`` is the motivating case.

    Returns
    -------
    numpy.ndarray
        1-D float64 array with values in ``{0.0, 1.0}``.

    Raises
    ------
    ValueError
        If any value is outside ``{0, 1}``, or only one class is present
        while ``require_both_classes`` is true.
    """
    arr = np.asarray(y, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"y must be a 1-D array, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("y must contain only finite values")
    if not np.all((arr == 0.0) | (arr == 1.0)):
        raise ValueError("y must be binary with values in {0, 1}")
    if arr.size == 0:
        raise ValueError("y must not be empty")
    if require_both_classes and arr.min() == arr.max():
        raise ValueError("y must contain both classes")
    return arr


def validate_weights(w: object, n: int) -> np.ndarray:
    """Coerce sample weights to a 1-D positive float64 array of length ``n``.

    Parameters
    ----------
    w : array_like or None
        Sample weights; ``None`` yields unit weights.
    n : int
        Expected length.

    Returns
    -------
    numpy.ndarray
        1-D float64 array of positive weights.

    Raises
    ------
    ValueError
        If the length differs from ``n`` or any weight is not strictly positive.
    """
    if w is None:
        return np.ones(n, dtype=np.float64)
    arr = np.asarray(w, dtype=np.float64)
    if arr.ndim != 1 or arr.shape[0] != n:
        raise ValueError(f"sample_weight must have length {n}, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)) or np.any(arr <= 0.0):
        raise ValueError("sample_weight must contain only positive finite values")
    return arr


def validate_cv(cv: object, y: np.ndarray, *, held_out_both_classes: bool = False) -> int:
    """Validate a fold count for stratified cross-fitting on binary ``y``.

    Parameters
    ----------
    cv : int
        Fold count; an integer ``>= 2``.
    y : numpy.ndarray
        Binary target in ``{0.0, 1.0}``.
    held_out_both_classes : bool, keyword-only
        Also require every held-out fold to contain both classes, i.e. at
        least ``cv`` members per class. Needed wherever something is fitted
        or scored on a single held-out fold (per-fold calibrators, per-fold
        selection scores); a pooled out-of-fold fit only needs the training
        folds to see both classes.

    Returns
    -------
    int
        ``cv`` as an int.

    Raises
    ------
    ValueError
        If ``cv`` is not an integer ``>= 2``, or a class has fewer than two
        members (some training fold would then miss that class), or — with
        ``held_out_both_classes`` — fewer than ``cv`` members.
    """
    if isinstance(cv, bool) or not isinstance(cv, (int, np.integer)) or int(cv) < 2:
        raise ValueError(f"cv must be an integer >= 2, got {cv!r}")
    n_neg, n_pos = int(np.sum(y == 0.0)), int(np.sum(y == 1.0))
    n_min = min(n_neg, n_pos)
    if n_min < 2:
        raise ValueError(
            f"cross-fitting needs at least 2 observations of each class; the rarer "
            f"class has {n_min}"
        )
    if held_out_both_classes and n_min < int(cv):
        raise ValueError(
            f"cv={int(cv)} needs at least {int(cv)} observations of each class so that "
            f"every held-out fold contains both classes; y has {n_pos} positives and "
            f"{n_neg} negatives. Use cv <= {n_min} (or more data)"
        )
    return int(cv)


def stratified_folds(y: np.ndarray, cv: int, random_state: object) -> np.ndarray:
    """Fold index per row, stratified by class, shuffled with ``random_state``."""
    rng = np.random.default_rng(random_state)  # type: ignore[arg-type]
    folds = np.empty(len(y), dtype=np.int64)
    for cls in (0.0, 1.0):
        idx = np.flatnonzero(y == cls)
        perm = rng.permutation(idx)
        folds[perm] = np.arange(len(perm)) % cv
    return folds


def validate_space(space: str) -> None:
    """``space`` must be ``"probability"`` or ``"logit"``."""
    validate_choice("space", space, ("probability", "logit"))


def validate_positive_int(value: object, name: str) -> int:
    """``value`` must be an integer ``>= 1`` (bool rejected)."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or int(value) < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return int(value)


def validate_nonneg_int(value: object, name: str) -> int:
    """``value`` must be an integer ``>= 0`` (bool rejected)."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or int(value) < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    return int(value)


def validate_level(value: object, name: str) -> float:
    """``value`` must be a probability level strictly inside ``(0, 1)``."""
    level = float(value)  # type: ignore[arg-type]
    if not 0.0 < level < 1.0:
        raise ValueError(f"{name} must satisfy 0 < {name} < 1, got {value!r}")
    return level


# ----------------------------------------------------------------- composites


def validate_ypw(
    y: object,
    p: object,
    w: object = None,
    *,
    require_both_classes: bool = True,
    clip: bool = True,
    name: str = "p",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Validated ``(y, p, w)``: binary ``y``, scores ``p``, positive weights ``w``.

    :func:`validate_binary_y`, :func:`validate_scores` (named ``name``, clipped
    unless ``clip=False``), an equal-length check, and :func:`validate_weights`
    (all ones for ``w=None``).
    """
    y_arr = validate_binary_y(y, require_both_classes=require_both_classes)
    p_arr = validate_scores(p, name=name, clip=clip)
    if len(y_arr) != len(p_arr):
        raise ValueError(f"y and {name} must have equal length, got {len(y_arr)} and {len(p_arr)}")
    return y_arr, p_arr, validate_weights(w, len(p_arr))


def cv_splits(
    cv: object, y: np.ndarray, random_state: object, *, held_out_both_classes: bool = False
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Validated stratified folds as ``(train, held_out)`` boolean masks, one pair per fold.

    ``cv`` is checked by :func:`validate_cv`; the folds are
    :func:`stratified_folds`.
    """
    k = validate_cv(cv, y, held_out_both_classes=held_out_both_classes)
    folds = stratified_folds(y, k, random_state)
    return [(folds != f, folds == f) for f in range(k)]


def validate_choice(name: str, value: object, choices: tuple[object, ...]) -> None:
    """``value`` must be one of ``choices`` (the message lists them in order)."""
    if value not in choices:
        opts = [repr(c) for c in choices]
        listed = " or ".join(opts) if len(opts) <= 2 else ", ".join(opts[:-1]) + f", or {opts[-1]}"
        raise ValueError(f"{name} must be {listed}, got {value!r}")


_P = ParamSpec("_P")
_R = TypeVar("_R")


def renamed_kwargs(**renames: str) -> Callable[[Callable[_P, _R]], Callable[_P, _R]]:
    """Accept deprecated keyword names (``old="new"``) until 0.5.0.

    An old keyword is forwarded under its new name with a
    ``DeprecationWarning``; passing both the old and the new name raises
    ``TypeError``.
    """

    def decorate(func: Callable[_P, _R]) -> Callable[_P, _R]:
        @functools.wraps(func)
        def wrapper(*args: _P.args, **kwargs: _P.kwargs) -> _R:
            for old, new in renames.items():
                if old in kwargs:
                    if new in kwargs:
                        raise TypeError(
                            f"{func.__qualname__}() got both {old!r} (deprecated) and {new!r}; "
                            f"pass only {new!r}"
                        )
                    warnings.warn(
                        f"{old} is deprecated, use {new}; it will be removed in 0.5.0",
                        DeprecationWarning,
                        stacklevel=2,
                    )
                    kwargs[new] = kwargs.pop(old)
            return func(*args, **kwargs)

        return wrapper

    return decorate
