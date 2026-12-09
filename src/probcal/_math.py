"""Numerical core: PAVA, IRLS logistic regression, special functions, LOESS, spline basis.

Pure numpy + stdlib. Special functions are hand-rolled (continued fractions, series,
``math.erfc``/``math.lgamma``) and verified against scipy in
``tests/test_math_reference.py``.
"""

import math
import warnings
from collections.abc import Callable, Iterator, Sequence
from typing import NamedTuple

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from ._validation import EPS

_FPMIN = 1e-300
_CF_EPS = 1e-16
_CF_MAX_ITER = 500

# ------------------------------------------------------------------ logit / expit


def logit(p: object) -> np.ndarray:
    """Log-odds of ``p``, clipped to keep the output finite.

    Parameters
    ----------
    p : array_like
        Probabilities; values outside ``[1e-12, 1 - 1e-12]`` are clipped.

    Returns
    -------
    numpy.ndarray
        ``log(p / (1 - p))`` elementwise.
    """
    arr = np.clip(np.asarray(p, dtype=np.float64), EPS, 1.0 - EPS)
    return np.log(arr) - np.log1p(-arr)


_LOGIT_CLIP = float(logit(1.0 - EPS))
"""``logit`` of the upper clipping bound, ~27.631 (== ``-logit(1e-12)``).

A probability-space result whose raw logit exceeds this magnitude rounds into
the package-wide ``[1e-12, 1 - 1e-12]`` clipping zone and cannot round-trip
through any forward entry point; inverse maps refuse rather than return it.
"""


def expit(z: object) -> np.ndarray:
    """Logistic sigmoid ``1 / (1 + exp(-z))``, overflow-safe.

    Parameters
    ----------
    z : array_like
        Logits; any real values, including large magnitudes.

    Returns
    -------
    numpy.ndarray
        Probabilities in ``[0, 1]``.
    """
    arr = np.asarray(z, dtype=np.float64)
    out = np.empty_like(arr)
    pos = arr >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-arr[pos]))
    ez = np.exp(arr[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def logit1(p: float) -> float:
    """Scalar :func:`logit` (same clipping), returning a Python float."""
    q = min(max(float(p), EPS), 1.0 - EPS)
    return math.log(q) - math.log1p(-q)


def expit1(z: float) -> float:
    """Scalar :func:`expit`, overflow-safe, returning a Python float."""
    z = float(z)
    if z >= 0.0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def exponent_weights(w: np.ndarray) -> np.ndarray:
    """Likelihood-ratio exponents ``min(1, w / mean(w))`` of one factor.

    Normalizing to mean 1 makes the exponents invariant to rescaling every
    weight by a constant; capping at 1 keeps the factor an e-value for any
    positive weights (by Jensen, ``E[LR**u] <= E[LR]**u = 1``). Constant weights,
    including unit weights, return exactly ones.
    """
    if w.size == 0 or is_uniform(w):
        return np.ones_like(w)
    return np.minimum(1.0, w / np.mean(w))


def bern_loglik(y: np.ndarray, q: np.ndarray, w: np.ndarray) -> float:
    """Weighted Bernoulli log-likelihood ``sum(w (y log q + (1 - y) log(1 - q)))``.

    ``q`` is clipped to ``[EPS, 1 - EPS]`` so outcomes at a forecast of 0 or 1
    stay finite.
    """
    q = np.clip(q, EPS, 1.0 - EPS)
    return float(np.sum(w * (y * np.log(q) + (1.0 - y) * np.log1p(-q))))


def bern_log_lr(y: np.ndarray, p_null: np.ndarray, q_alt: np.ndarray, w: np.ndarray) -> float:
    """Weighted log Bernoulli likelihood ratio of ``q_alt`` against ``p_null``."""
    return float(bern_log_lr_rows(y, p_null, q_alt, w))


def logsumexp(values: np.ndarray) -> float:
    """Overflow-safe ``log(sum(exp(values)))``."""
    m = float(np.max(values))
    return m + float(np.log(np.sum(np.exp(values - m))))


# ------------------------------------------------------------------ 1-D solvers


def bisect(
    f: Callable[[float], float],
    lo: float,
    hi: float,
    tol: float = 1e-12,
    max_iter: int = 200,
) -> float:
    """Root of ``f`` on ``[lo, hi]`` by bisection.

    Parameters
    ----------
    f : callable
        Continuous function with ``f(lo)`` and ``f(hi)`` of opposite sign.
    lo, hi : float
        Bracketing interval.
    tol : float
        Absolute interval tolerance.
    max_iter : int
        Iteration cap.

    Returns
    -------
    float
        The bracketed root.

    Raises
    ------
    ValueError
        If the bracket does not straddle a sign change.
    """
    flo, fhi = f(lo), f(hi)
    if flo == 0.0:
        return lo
    if fhi == 0.0:
        return hi
    if flo * fhi > 0.0:
        raise ValueError("bisect: f(lo) and f(hi) must have opposite signs")
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        fmid = f(mid)
        if fmid == 0.0 or (hi - lo) < tol:
            return mid
        if flo * fmid < 0.0:
            hi = mid
        else:
            lo, flo = mid, fmid
    return 0.5 * (lo + hi)


# ------------------------------------------------------------------ special functions

_lgamma_ufunc = np.frompyfunc(math.lgamma, 1, 1)


def lgamma_vec(x: object) -> np.ndarray:
    """Vectorized ``math.lgamma`` cast to float64."""
    return np.asarray(_lgamma_ufunc(np.asarray(x, dtype=np.float64)), dtype=np.float64)


def _lentz_step(an: float, bn: float, c: float, d: float) -> tuple[float, float, float]:
    """One modified-Lentz update for the term ``an / (bn + ...)``: new ``(c, d, delta)``."""
    d = bn + an * d
    if abs(d) < _FPMIN:
        d = _FPMIN
    c = bn + an / c
    if abs(c) < _FPMIN:
        c = _FPMIN
    d = 1.0 / d
    return c, d, d * c


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for the incomplete beta (modified Lentz)."""
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < _FPMIN:
        d = _FPMIN
    d = 1.0 / d
    h = d
    for m in range(1, _CF_MAX_ITER + 1):
        m2 = 2 * m
        c, d, delta = _lentz_step(m * (b - m) * x / ((qam + m2) * (a + m2)), 1.0, c, d)
        h *= delta
        c, d, delta = _lentz_step(-(a + m) * (qab + m) * x / ((a + m2) * (qap + m2)), 1.0, c, d)
        h *= delta
        if abs(delta - 1.0) < _CF_EPS:
            break
    return h


def _betainc_scalar(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    ln_front = (
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    )
    front = math.exp(ln_front)
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def betainc(a: float, b: float, x: object) -> np.ndarray:
    """Regularized incomplete beta function ``I_x(a, b)``.

    Computed by the Lentz continued fraction with the standard symmetry
    split at ``x = (a + 1) / (a + b + 2)``.

    Parameters
    ----------
    a, b : float
        Positive shape parameters.
    x : array_like
        Evaluation points in ``[0, 1]``.

    Returns
    -------
    numpy.ndarray
        ``I_x(a, b)`` elementwise.
    """
    arr = np.asarray(x, dtype=np.float64)
    flat = arr.reshape(-1)
    out = np.array([_betainc_scalar(float(a), float(b), float(v)) for v in flat])
    return out.reshape(arr.shape)


def _gammainc_pq_scalar(s: float, x: float) -> tuple[float, float]:
    """``(P(s, x), Q(s, x))``, each computed directly where it is accurate.

    The series converges for ``x < s + 1`` and yields ``P``; the continued
    fraction yields ``Q``. The complement is formed by subtraction only on
    the side where it is not small, so neither tail loses relative precision.
    """
    if x <= 0.0:
        return 0.0, 1.0
    ln_scale = -x + s * math.log(x) - math.lgamma(s)
    if x < s + 1.0:
        # Series representation of P(s, x).
        term = 1.0 / s
        total = term
        denom = s
        for _ in range(_CF_MAX_ITER):
            denom += 1.0
            term *= x / denom
            total += term
            if abs(term) < abs(total) * _CF_EPS:
                break
        p = total * math.exp(ln_scale)
        return p, 1.0 - p
    # Continued fraction for Q(s, x) (modified Lentz).
    b0 = x + 1.0 - s
    c = 1.0 / _FPMIN
    d = 1.0 / b0
    h = d
    for i in range(1, _CF_MAX_ITER + 1):
        b0 += 2.0
        c, d, delta = _lentz_step(-i * (i - s), b0, c, d)
        h *= delta
        if abs(delta - 1.0) < _CF_EPS:
            break
    q = math.exp(ln_scale) * h
    return 1.0 - q, q


def chi2_ppf(q: float, df: float) -> float:
    """Chi-square quantile function via bisection on the regularized ``P(df/2, x/2)``.

    Parameters
    ----------
    q : float
        Probability level in ``(0, 1)``.
    df : float
        Degrees of freedom.

    Returns
    -------
    float
        ``x`` such that ``P(df/2, x/2) = q``.
    """
    if not 0.0 < q < 1.0:
        raise ValueError("chi2_ppf: q must lie in (0, 1)")

    def cdf(x: float) -> float:
        return _gammainc_pq_scalar(df / 2.0, x / 2.0)[0]

    hi = df + 10.0 * math.sqrt(2.0 * df) + 10.0
    while cdf(hi) < q:
        hi *= 2.0
    return bisect(lambda x: cdf(x) - q, 0.0, hi, tol=1e-12)


def chi2_sf(x: float, df: float) -> float:
    """Chi-square upper tail ``P(X > x)``, accurate far into the tail.

    Uses the regularized *upper* incomplete gamma ``Q(df/2, x/2)`` directly
    rather than ``1 - P``, so p-values below ``1e-16`` do not round to 0.

    Parameters
    ----------
    x : float
        Statistic value (``<= 0`` gives 1.0).
    df : float
        Positive degrees of freedom.

    Returns
    -------
    float
        Upper-tail probability.
    """
    return _gammainc_pq_scalar(float(df) / 2.0, float(x) / 2.0)[1]


def beta_ppf(q: float, a: float, b: float) -> float:
    """Beta(a, b) quantile function via bisection on :func:`betainc`.

    Parameters
    ----------
    q : float
        Probability level in ``(0, 1)``.
    a, b : float
        Positive shape parameters.

    Returns
    -------
    float
        ``x`` such that ``I_x(a, b) = q``.
    """
    if not 0.0 < q < 1.0:
        raise ValueError("beta_ppf: q must lie in (0, 1)")
    return bisect(lambda x: float(betainc(a, b, x)) - q, 0.0, 1.0, tol=1e-12)


def norm_sf(x: float) -> float:
    """Standard normal upper tail ``1 - Phi(x)`` via ``erfc`` (tail-accurate)."""
    return 0.5 * math.erfc(float(x) / math.sqrt(2.0))


# ------------------------------------------------------------------ PAVA


class PavaResult(NamedTuple):
    """Pool-adjacent-violators fit with its block structure."""

    fitted: np.ndarray
    block_start: np.ndarray
    block_mean: np.ndarray
    block_weight: np.ndarray


def pava(y: object, w: object) -> PavaResult:
    """Weighted isotonic regression by pool-adjacent-violators.

    Solves ``min sum w_i (y_i - m_i)^2`` subject to ``m`` non-decreasing, in
    amortized O(n) with preallocated block arrays.

    Parameters
    ----------
    y : array_like
        Response values in their given (sorted-by-score) order.
    w : array_like
        Positive weights, same length as ``y``.

    Returns
    -------
    PavaResult
        ``fitted`` (block means expanded to observations), ``block_start``
        (index of each block's first observation), ``block_mean`` and
        ``block_weight`` (pooled means and total weights per block).
    """
    y_arr = np.asarray(y, dtype=np.float64)
    w_arr = np.asarray(w, dtype=np.float64)
    n = y_arr.shape[0]
    start = np.empty(n, dtype=np.int64)
    mean = np.empty(n, dtype=np.float64)
    weight = np.empty(n, dtype=np.float64)
    k = -1
    for i in range(n):
        k += 1
        start[k] = i
        mean[k] = y_arr[i]
        weight[k] = w_arr[i]
        while k > 0 and mean[k - 1] > mean[k]:
            total = weight[k - 1] + weight[k]
            mean[k - 1] = (weight[k - 1] * mean[k - 1] + weight[k] * mean[k]) / total
            weight[k - 1] = total
            k -= 1
    n_blocks = k + 1
    sizes = np.diff(np.append(start[:n_blocks], n))
    return PavaResult(
        fitted=np.repeat(mean[:n_blocks], sizes),
        block_start=start[:n_blocks].copy(),
        block_mean=mean[:n_blocks].copy(),
        block_weight=weight[:n_blocks].copy(),
    )


# ------------------------------------------------------------------ IRLS logistic


class IrlsResult(NamedTuple):
    """IRLS logistic regression fit."""

    beta: np.ndarray
    converged: bool
    separation: bool
    nll: float


_STALL_STEP_TOL = 1e-5
"""Relative full-Newton-step bound under which a line-search stall still counts
as convergence: at a genuine optimum the objective stops decreasing in floating
point once the step is ~sqrt(eps) relative, well below this; along a
quasi-separation ray the full step stays O(1 / margin) and never gets there."""


def irls_logistic(
    X: object,
    y: object,
    w: object = None,
    ridge: float = 0.0,
    offset: object = None,
    max_iter: int = 100,
    tol: float = 1e-10,
    *,
    penalty: object = None,
) -> IrlsResult:
    """Logistic regression by Newton/IRLS with monotone descent.

    Minimizes ``sum w * (softplus(eta) - y * eta) + 0.5 * beta' Q beta`` with
    ``eta = X beta + offset`` and ``Q = ridge * I + penalty``. Each Newton step
    is halved until it does not increase the objective, so the iteration never
    diverges.

    **Convergence** is judged on the *full* Newton step, never on a halved one:
    the fit is ``converged`` when ``max|H^-1 g| < tol * (1 + max|beta|)``. If
    the line search stalls (no step strictly decreases the objective in
    floating point) the fit counts as converged only when the full step is
    already below ``1e-5`` relative — the floating-point floor at a genuine
    optimum; along a quasi-separation ray the full step stays O(1 / margin)
    while the gradient vanishes, so a stall there is never convergence.

    **Separation** is declared only for effectively binary targets (every
    ``y`` within ``1e-9`` of 0 or 1) on fits without a ridge term, when every
    observation sits on the correct side by more than 10 log-odds from the
    design's own contribution (``eta - offset``) while the gradient is still
    large (the signature of a nonexistent MLE), when the Hessian is singular,
    or when the iteration ends unconverged (the divergence signature of
    quasi-separation, whose full Newton step stays O(1) while the gradient
    vanishes); the function then warns and returns a ridge-regularized refit
    (``ridge=1e-6`` on top of ``penalty``), which is coercive and expected to
    report ``converged=True``. A ``penalty`` matrix with a null space (e.g. a
    roughness penalty that leaves linear terms free) does not prevent
    separation along that null space, so it does not switch detection off.
    Soft targets (as produced by Platt target smoothing) make the objective
    coercive, so ``separation`` is never ``True`` for them; failures surface
    only as ``converged=False`` or a singular-Hessian ridge fallback.

    Parameters
    ----------
    X : array_like of shape (n, k)
        Design matrix (include an intercept column if wanted).
    y : array_like of shape (n,)
        Binary responses in ``{0, 1}`` (soft targets in ``[0, 1]`` are
        accepted, as required by Platt target smoothing).
    w : array_like or None
        Observation weights; ``None`` means unit weights.
    ridge : float
        L2 penalty ``0.5 * ridge * |beta|^2``.
    offset : array_like or None
        Fixed additive term of the linear predictor (coefficient 1).
    max_iter : int
        Newton iteration cap.
    tol : float
        Convergence tolerance on the max absolute full Newton step, relative
        to ``1 + max|beta|``.
    penalty : array_like of shape (k, k) or None, keyword-only
        Symmetric positive semi-definite quadratic penalty
        ``0.5 * beta' penalty beta`` (e.g. ``lam * D'D`` for a penalized
        spline), added to the ridge term.

    Returns
    -------
    IrlsResult
        Coefficients plus ``converged``, ``separation`` and the final
        penalized objective value ``nll``.
    """
    X_arr = np.asarray(X, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    n, k = X_arr.shape
    w_arr = np.ones(n) if w is None else np.asarray(w, dtype=np.float64)
    off = np.zeros(n) if offset is None else np.asarray(offset, dtype=np.float64)
    pen = np.zeros((k, k)) if penalty is None else np.asarray(penalty, dtype=np.float64)
    quad = ridge * np.eye(k) + pen

    # Separation is a binary-target concept: soft targets make the objective
    # coercive, so a finite minimizer always exists.
    binary = bool(np.all((y_arr < 1e-9) | (y_arr > 1.0 - 1e-9)))
    detect = binary and ridge == 0.0
    sign = 2.0 * y_arr - 1.0

    def nll_at(beta: np.ndarray, eta: np.ndarray) -> float:
        # Overflow-safe softplus(eta) - y*eta; never log(mu) on saturated mu.
        softplus = np.maximum(eta, 0.0) + np.log1p(np.exp(-np.abs(eta)))
        return float(np.sum(w_arr * (softplus - y_arr * eta))) + 0.5 * float(beta @ quad @ beta)

    beta = np.zeros(k)
    eta = off.copy()
    obj = nll_at(beta, eta)
    separation = False
    singular = False
    converged = False
    for _ in range(max_iter):
        mu = expit(eta)
        grad = X_arr.T @ (w_arr * (y_arr - mu)) - quad @ beta
        grad_inf = float(np.max(np.abs(grad)))
        tol_grad = 1e-8 * (1.0 + abs(obj))
        if detect and float(np.min(sign * (eta - off))) > 10.0 and grad_inf > tol_grad:
            # Every point classified correctly by > 10 log-odds *by the design
            # itself* (offset excluded: it is not under the coefficients'
            # control) yet the likelihood still improves by pushing beta
            # outward: no MLE.
            separation = True
            break
        wt = w_arr * mu * (1.0 - mu)
        hess = (X_arr * wt[:, None]).T @ X_arr + quad
        try:
            step = np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError:
            singular = True
            separation = binary
            break
        if not np.all(np.isfinite(step)):
            singular = True
            separation = binary
            break
        step_rel = float(np.max(np.abs(step))) / (1.0 + float(np.max(np.abs(beta))))
        eta_step = X_arr @ step
        accepted = False
        for _ in range(31):  # step-halving: accept beta + step / 2**j, j in {0, ..., 30}
            beta_new = beta + step
            eta_new = eta + eta_step
            obj_new = nll_at(beta_new, eta_new)
            if obj_new <= obj:
                accepted = True
                break
            step = 0.5 * step
            eta_step = 0.5 * eta_step
        stalled = not accepted or obj_new == obj
        if accepted:
            beta, eta, obj = beta_new, eta_new, obj_new
        if stalled:
            # Line-search stall (no strict decrease left in floating point):
            # converged only if the *full* step was already negligible — the
            # floor at a genuine optimum — never merely because the gradient
            # vanished along a runaway (quasi-separation) direction.
            converged = step_rel < _STALL_STEP_TOL
            break
        if step_rel < tol:
            converged = True
            break

    if detect and not (converged or separation or singular):
        # Ending unconverged on an unpenalized binary fit is the divergence
        # signature of quasi-separation: tied boundary points keep the
        # per-point margin near zero, so the margin rule cannot fire, while
        # the Hessian stays numerically nonsingular as beta runs away.
        separation = True

    if (separation or singular) and ridge == 0.0:
        reason = "separation detected" if separation else "singular Hessian"
        warnings.warn(
            f"irls_logistic: {reason}; returning ridge-regularized fit (ridge=1e-6)",
            UserWarning,
            stacklevel=2,
        )
        ridged = irls_logistic(
            X_arr, y_arr, w=w_arr, ridge=1e-6, offset=off, max_iter=max_iter, tol=tol, penalty=pen
        )
        return IrlsResult(
            beta=ridged.beta, converged=ridged.converged, separation=separation, nll=ridged.nll
        )
    return IrlsResult(beta=beta, converged=converged, separation=separation, nll=obj)


# ------------------------------------------------------------------ LOESS


# Elements per gathered window block in ``_loess_fit_sorted_vec``. Anchors are
# processed in blocks of ``_LOESS_BLOCK // r`` so the (block x r) window matrix
# and its temporaries stay cache-resident regardless of n: at n=1e4 (r=7500)
# that is 4 anchors per block, at n=1e6 (r=750000) one. Measured at n=1e4,
# 512 anchors: 0.045s here against 0.083s at 1 << 20 and 0.062s at 1 << 17 --
# a locality effect, not an arithmetic one. Block size does not affect the
# result: each anchor's row is reduced independently.
_LOESS_BLOCK = 1 << 15


def _loess_window_starts(xs: np.ndarray, evs: np.ndarray, r: int) -> np.ndarray:
    """Window start index per eval point: the leftmost minimal-width r-window.

    For 1-D x the r-nearest-neighbor window is contiguous in sorted order. The
    reference two-pointer loop (kept in ``tests/test_math.py``) advances its
    window while ``xs[i + r] - x0 < x0 - xs[i]``; distance ties resolve to the
    leftmost minimal-width window. Both
    sides of that comparison are monotone in ``i`` (IEEE subtraction is), so the
    windows that fail it are upward-closed and the loop's answer is the *first*
    ``i`` that fails — found here without the two-pointer walk. ``xs[i] +
    xs[i + r]`` is likewise non-decreasing, so one ``searchsorted`` against
    ``2 * x0`` lands on that index or within a few of it; the two exact-
    comparison sweeps then move to the loop's index, since the sum form and the
    difference form round differently (``0.3 - 0.2 < 0.2 - 0.1`` while
    ``0.1 + 0.3 == 2 * 0.2``). Both sweeps are monotone and bounded by ``n - r``.

    The forward sweep does fire, routinely, on quantized scores — 156 index
    steps across the 42 distinct anchors of 2-dp-rounded ``make_pd_portfolio``
    at n=4000/frac=0.75, 538 at frac=0.2, 3987 at n=1e5 — and not at all on the
    tie-free portfolios (0 steps at both sizes). The backward sweep has not been
    observed to fire. The result is exact either way; the cost is bounded, and
    measured at 20% of ``_loess_fit_sorted_vec`` at n=1e5 on 2-dp scores against
    a negligible share on continuous ones.
    """
    n = xs.shape[0]
    limit = n - r
    if limit <= 0:
        return np.zeros(evs.shape[0], dtype=np.intp)
    start = np.minimum(np.searchsorted(xs[:limit] + xs[r:], 2.0 * evs, side="left"), limit).astype(
        np.intp
    )
    while True:
        right = xs[np.minimum(start + r, n - 1)]
        advance = (start < limit) & ((right - evs) < (evs - xs[start]))
        if not advance.any():
            break
        start = start + advance
    while True:
        prev = np.maximum(start - 1, 0)
        retreat = (start > 0) & ~((xs[prev + r] - evs) < (evs - xs[prev]))
        if not retreat.any():
            break
        start = start - retreat
    return start


def _loess_fit_sorted_vec(
    xs: np.ndarray,
    ys: np.ndarray,
    evs: np.ndarray,
    r: int,
    degree: int,
    ws: np.ndarray | None = None,
) -> np.ndarray:
    """LOESS at sorted eval points: tricube-weighted local fits on r-windows.

    The single LOESS engine. Anchors are processed in blocks of
    ``_LOESS_BLOCK // r`` so the gathered (block x r) window matrix stays
    cache-resident; every window has exactly ``r`` points, so the gather is
    rectangular. ``xs`` and ``evs`` must already be sorted ascending.
    ``ws`` (sample weights aligned with ``xs``) multiplies the tricube
    weights; the windows and the bandwidth are the unweighted ones, and a
    window collapsed to one distinct ``x`` returns the weighted mean. ``None``
    is the unweighted fit, and all-unit ``ws`` take the same arithmetic.
    Other weights solve the local line about the window's weighted mean
    (:func:`_loess_centred_linear`), which stays accurate at extreme weight
    ratios where ``sw * swxx - swx**2`` cancels.

    Against the per-point reference loop in ``tests/test_math.py`` the only
    intended difference is the tricube cube, taken by multiplication
    (``u * u * u``) rather than ``** 3`` (libm ``pow``, ~10x the cost): at
    most one ulp per weight on a well-conditioned window, measured <= 4.3e-15
    absolute on fitted values over 720 portfolio configurations
    (continuous, 2-dp and 3-dp scores; frac 0.2/0.75; degree 0/1).

    On a *rank-deficient* window — every non-zero tricube weight on one
    distinct ``x``, which happens when the far half of the window lies at
    exactly the bandwidth ``h`` — ``det`` is pure cancellation (~1e-23 rather
    than 0) and can land on either side of the ``abs(det) < _FPMIN`` guard.
    Such a window's local *linear* fit is undefined, so rows whose ``det`` is
    within ``1e-9`` of ``sw * swxx`` are checked for it exactly (one distinct
    ``x`` among the positive weights) and take the ``swy / sw`` branch (the
    weighted mean, what the fit degenerates to) rather than dividing by
    cancellation noise.
    """
    m = evs.shape[0]
    start = _loess_window_starts(xs, evs, r)
    out = np.empty(m, dtype=np.float64)
    windows_x = sliding_window_view(xs, r)
    windows_y = sliding_window_view(ys, r)
    windows_w = None if ws is None else sliding_window_view(ws, r)
    # Non-unit weights: solve the local line about the window's weighted mean
    # (unit weights keep the uncentred normal equations, matching w=None).
    centred = ws is not None and not bool(np.all(ws == 1.0))
    block = max(1, _LOESS_BLOCK // max(r, 1))
    for lo in range(0, m, block):
        hi = min(lo + block, m)
        s = start[lo:hi]
        x0 = evs[lo:hi]
        xw = windows_x[s]
        yw = windows_y[s]
        xc = xw - x0[:, None]
        h = np.maximum(x0 - xs[s], xs[s + r - 1] - x0)
        degenerate = h == 0.0
        u = np.abs(xc) / np.where(degenerate, 1.0, h)[:, None]
        cube = u * u * u
        tri = np.clip(1.0 - cube, 0.0, None)
        wts = tri * tri * tri
        if windows_w is not None:
            wts = wts * windows_w[s]
        if degree == 0:
            ww = np.maximum(wts, _FPMIN)
            vals = (ww * yw).sum(axis=1) / ww.sum(axis=1)
        else:
            wxc = wts * xc
            sw = wts.sum(axis=1)
            swx = wxc.sum(axis=1)
            swxx = (wxc * xc).sum(axis=1)
            swy = (wts * yw).sum(axis=1)
            swxy = (wxc * yw).sum(axis=1)
            det = sw * swxx - swx * swx
            singular = np.abs(det) < _FPMIN
            # A rank-deficient window (every non-zero weight on one distinct
            # x) has det == 0 only up to cancellation noise, which can escape
            # the guard; near-zero det rows are checked for it exactly.
            suspect = ~singular & (np.abs(det) <= 1e-9 * sw * swxx)
            if suspect.any():
                rows = np.flatnonzero(suspect)
                pos = wts[rows] > 0.0
                xr = xw[rows]
                lo_x = np.where(pos, xr, np.inf).min(axis=1)
                singular[rows[lo_x == np.where(pos, xr, -np.inf).max(axis=1)]] = True
            if centred:
                vals = _loess_centred_linear(xc, xw, yw, wts, sw, swx, swy)
            else:
                vals = np.where(
                    singular,
                    swy / np.maximum(sw, _FPMIN),
                    (swxx * swy - swx * swxy) / np.where(singular, 1.0, det),
                )
        # ``yw.mean(axis=1)`` is another full pass over the block; only pay it
        # when some window actually collapsed to a single distinct x.
        if degenerate.any():
            if windows_w is None:
                flat = yw.mean(axis=1)
            else:
                sw_win = windows_w[s]
                flat = (sw_win * yw).sum(axis=1) / sw_win.sum(axis=1)
            vals = np.where(degenerate, flat, vals)
        out[lo:hi] = vals
    return out


def _loess_centred_linear(
    xc: np.ndarray,
    xw: np.ndarray,
    yw: np.ndarray,
    wts: np.ndarray,
    sw: np.ndarray,
    swx: np.ndarray,
    swy: np.ndarray,
) -> np.ndarray:
    """Weighted local-linear fit at ``xc = 0``, centred on the weighted mean.

    ``ybar + slope * (0 - xbar)`` with ``xbar = swx / sw``: the centred sums
    avoid the cancellation in ``sw * swxx - swx**2`` when the weights span
    many orders of magnitude (there ``det`` can round to 0 or to noise, so it
    is not used). A window whose positive weights sit on one distinct ``x``
    (checked exactly) has no local line and takes the weighted mean.
    """
    pos = wts > 0.0
    singular = np.where(pos, xw, np.inf).min(axis=1) >= np.where(pos, xw, -np.inf).max(axis=1)
    sw_safe = np.maximum(sw, _FPMIN)
    xbar = swx / sw_safe
    ybar = swy / sw_safe
    dx = xc - xbar[:, None]
    wdx = wts * dx
    sxx = (wdx * dx).sum(axis=1)
    sxy = (wdx * (yw - ybar[:, None])).sum(axis=1)
    flat = singular | (sxx <= 0.0)
    return np.where(flat, ybar, ybar - xbar * (sxy / np.where(flat, 1.0, sxx)))


def _tie_means(
    xs: np.ndarray, ys: np.ndarray, ws: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray | None]:
    """Replace each ``y`` by the mean ``y`` of its block of tied (sorted) ``x``.

    The r-nearest-neighbour window can cut through a block of tied ``x``,
    and which of the tied rows it keeps would then depend on input order.
    The local fit is linear in ``y`` with coefficients that depend only on
    ``x``, so fitting on block means is exactly the average of the fit over
    every ordering of the tied rows; a block entirely inside the window
    contributes the same sum either way. Blocks are summed in ``y`` order,
    so the means do not depend on row order either.

    With sample weights ``ws`` each tied row becomes ``(mean w, weighted
    mean y)`` of its block: a block entirely inside the window contributes
    the same weighted sums, and a cut block contributes the same amount
    whichever of its rows the window keeps, so the weighted fit is
    tie-order invariant too. Without ties ``ys`` and ``ws`` are returned
    unchanged (the same arrays).
    """
    n = xs.shape[0]
    if n < 2:
        return ys, ws
    brk = xs[1:] != xs[:-1]
    if bool(brk.all()):
        return ys, ws
    starts = np.flatnonzero(np.concatenate(([True], brk)))
    counts = np.diff(np.append(starts, n))
    if ws is None:
        ys_canon = ys[np.lexsort((ys, xs))]
        return np.repeat(np.add.reduceat(ys_canon, starts) / counts, counts), None
    canon = np.lexsort((ws, ys, xs))
    w_canon = ws[canon]
    w_sum = np.add.reduceat(w_canon, starts)
    wy_sum = np.add.reduceat(w_canon * ys[canon], starts)
    return np.repeat(wy_sum / w_sum, counts), np.repeat(w_sum / counts, counts)


def loess(
    x: object,
    y: object,
    frac: float = 0.75,
    degree: int = 1,
    xeval: object = None,
    *,
    grid_size: int | None = None,
    presorted: bool = False,
    w: object = None,
) -> np.ndarray:
    """Tricube-weighted local polynomial regression (LOESS).

    Parameters
    ----------
    x, y : array_like
        Data points.
    frac : float
        Fraction of observations in each local window.
    degree : int
        Local polynomial degree, 0 (mean) or 1 (linear).
    xeval : array_like or None
        Points at which to evaluate the smoother; ``None`` evaluates at ``x``
        (the ICI use case).
    grid_size : int or None, keyword-only
        When set and ``xeval`` has more than ``grid_size`` points, fit only at
        ``grid_size`` equal-mass anchors (quantiles of the eval points, endpoints
        included, no extrapolation) and linearly interpolate between them.
        Windows and bandwidths are still computed against the full ``x``. This
        mirrors R ``stats::lowess``, whose ``delta`` parameter (default
        ``0.01 * diff(range(x))``) likewise fits at spaced points and
        interpolates. ``None`` (default) evaluates exactly at every point.

        Tied ``x`` values are fitted on the mean ``y`` of their tie block, so
        the result does not depend on the input order of tied rows (the
        average of the fit over all tie orderings); without ties this is the
        plain per-point fit.
    presorted : bool, keyword-only
        Declare that ``x`` is already sorted ascending, so the internal
        ``argsort`` (and the inverse permutation of the fitted values) can be
        skipped. Purely a throughput switch for callers that already hold a
        sorted copy — ``evaluate``'s bootstrap sorts each replicate once and
        shares that order across metrics. Output is unchanged when the
        declaration holds and meaningless when it does not; nothing checks it.
    w : array_like or None, keyword-only
        Positive sample weights, same length as ``x``, multiplying the
        tricube weight of each observation in every local fit. Windows,
        bandwidths and the singular-design fallback are those of the
        unweighted fit; tied ``x`` are fitted on their block's mean weight
        and weighted mean ``y``, so the result is again independent of the
        order of tied rows. ``None`` (default) is the unweighted fit; unit
        weights reproduce it exactly.

    Returns
    -------
    numpy.ndarray
        Fitted values at ``xeval``.
    """
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    ev = x_arr if xeval is None else np.asarray(xeval, dtype=np.float64)
    n = x_arr.shape[0]
    r = min(max(int(math.ceil(frac * n)), degree + 1), n)
    order = None if presorted else np.argsort(x_arr, kind="stable")
    xs, ys = (x_arr, y_arr) if order is None else (x_arr[order], y_arr[order])
    ws = None
    if w is not None:
        w_arr = np.asarray(w, dtype=np.float64)
        ws = w_arr if order is None else w_arr[order]
    ys, ws = _tie_means(xs, ys, ws)
    if grid_size is not None and ev.shape[0] > grid_size:
        anchors = np.unique(np.quantile(ev, np.linspace(0.0, 1.0, grid_size)))
        return np.interp(ev, anchors, _loess_fit_sorted_vec(xs, ys, anchors, r, degree, ws))
    if xeval is None:
        ev_order, evs = order, xs
    else:
        ev_order = np.argsort(ev, kind="stable")
        evs = ev[ev_order]
    fit = _loess_fit_sorted_vec(xs, ys, evs, r, degree, ws)
    if ev_order is None:
        return fit
    out = np.empty_like(fit)
    out[ev_order] = fit
    return out


# ------------------------------------------------------------------ natural cubic basis


def natural_cubic_basis(x: object, knots: object, *, deriv: int = 0) -> np.ndarray:
    """Natural cubic spline basis (Hastie–Tibshirani–Friedman §5.2.1).

    With knots ``xi_1 < ... < xi_K``, returns the K columns
    ``N_1 = 1``, ``N_2 = x`` and ``N_{k+2} = d_k - d_{K-1}`` where
    ``d_k(x) = [(x - xi_k)_+^3 - (x - xi_K)_+^3] / (xi_K - xi_k)``.
    The basis is linear beyond the boundary knots.

    Parameters
    ----------
    x : array_like
        Evaluation points.
    knots : array_like
        Strictly increasing interior knots, at least 3 of them.
    deriv : {0, 1, 2}, keyword-only
        Derivative order of the returned columns (0: the basis itself).

    Returns
    -------
    numpy.ndarray of shape (n, K)
        Basis matrix (or its ``deriv``-th derivative).
    """
    x_arr = np.asarray(x, dtype=np.float64)
    kn = np.asarray(knots, dtype=np.float64)
    n_knots = kn.shape[0]
    if n_knots < 3:
        raise ValueError("natural_cubic_basis: need at least 3 knots")
    if deriv not in (0, 1, 2):
        raise ValueError(f"natural_cubic_basis: deriv must be 0, 1 or 2, got {deriv!r}")
    power = 3 - deriv
    factor = (1.0, 3.0, 6.0)[deriv]

    def d(k: int) -> np.ndarray:
        num = (
            np.clip(x_arr - kn[k], 0.0, None) ** power - np.clip(x_arr - kn[-1], 0.0, None) ** power
        )
        return factor * num / (kn[-1] - kn[k])

    lead = (
        [np.ones_like(x_arr), x_arr],
        [np.zeros_like(x_arr), np.ones_like(x_arr)],
        [np.zeros_like(x_arr), np.zeros_like(x_arr)],
    )[deriv]
    cols = list(lead)
    d_last = d(n_knots - 2)
    for k in range(n_knots - 2):
        cols.append(d(k) - d_last)
    return np.column_stack(cols)


# ------------------------------------------------------------------ weighted quantile


def weighted_quantile(x: object, q: object, w: object) -> np.ndarray:
    """Weighted quantiles: the continuous weighted form of numpy's default rule.

    Each sorted observation sits at the midpoint ``m_i = C_i - w_i / 2`` of
    its own weight, where ``C_i`` is the cumulative weight through it; the
    plotting positions are those midpoints mapped affinely onto ``[0, 1]``,
    ``p_i = (m_i - m_1) / (m_n - m_1)``, and the quantile at ``q`` linearly
    interpolates ``(p_i, x_(i))``. With equal weights ``p_i = (i - 1) / (n -
    1)``, numpy's default ``method="linear"``, and the function returns
    ``np.quantile(x, q)`` itself (bit for bit). The positions are continuous
    in ``w``, so nearly equal weights give nearly the ``np.quantile`` answer
    rather than a different interpolation rule; rescaling ``w`` changes
    nothing.

    Parameters
    ----------
    x : array_like
        Sample values.
    q : array_like
        Probability level(s) in ``[0, 1]``.
    w : array_like
        Positive weights, same length as ``x``.

    Returns
    -------
    numpy.ndarray
        Interpolated weighted quantile(s) at ``q``.
    """
    x_arr = np.asarray(x, dtype=np.float64)
    w_arr = np.asarray(w, dtype=np.float64)
    q_arr = np.asarray(q, dtype=np.float64)
    if x_arr.shape[0] < 2 or is_uniform(w_arr):
        return np.asarray(np.quantile(x_arr, q_arr))
    order = np.argsort(x_arr, kind="stable")
    xs, ws = x_arr[order], w_arr[order]
    mid = np.cumsum(ws) - 0.5 * ws
    pos = (mid - mid[0]) / (mid[-1] - mid[0])
    return np.asarray(np.interp(q_arr, pos, xs))


# ------------------------------------------------------------- weight checks


def is_uniform(w: np.ndarray) -> bool:
    """``True`` for all-equal weights (``w`` non-empty)."""
    return bool(np.all(w == w[0]))


# ------------------------------------------------------------------ shared numerics helpers


def bern_log_lr_rows(
    y: np.ndarray, p_null: np.ndarray, q_alt: np.ndarray, w: np.ndarray
) -> np.ndarray:
    """:func:`bern_log_lr` of every row when ``p_null`` or ``q_alt`` is 2-D.

    One row per shift of a grid (see :func:`shifted_expit`), each reduced
    exactly as the 1-D :func:`bern_log_lr` reduces it.
    """
    q = np.clip(q_alt, EPS, 1.0 - EPS)
    p = np.clip(p_null, EPS, 1.0 - EPS)
    terms = y * (np.log(q) - np.log(p)) + (1.0 - y) * (np.log1p(-q) - np.log1p(-p))
    return np.asarray(np.sum(w * terms, axis=-1))


def shifted_expit(z: np.ndarray, shifts: np.ndarray) -> np.ndarray:
    """``expit(z + d)`` for every shift ``d``: a ``(len(shifts), len(z))`` array."""
    return expit(z[None, :] + np.asarray(shifts, dtype=np.float64)[:, None])


def quantile_grid(p: np.ndarray, size: int) -> np.ndarray:
    """``size`` equally spaced points from the 0.5th to the 99.5th percentile of ``p``."""
    return np.linspace(float(np.quantile(p, 0.005)), float(np.quantile(p, 0.995)), size)


def bootstrap_indices(
    rng: np.random.Generator,
    n: int,
    n_boot: int,
    *,
    strata: Sequence[np.ndarray] | None = None,
    accept: Callable[[np.ndarray], bool] | None = None,
    reject_msg: str = "100 consecutive bootstrap draws rejected",
) -> Iterator[np.ndarray]:
    """Case-resampling bootstrap: one with-replacement index array per replicate.

    Each replicate is ``rng.integers(0, n, n)``; with ``strata`` it is the
    concatenation, in the given order, of an independent draw of
    ``len(s)`` indices from each stratum ``s``. The draw order is fixed, so a
    seeded ``rng`` reproduces the same replicates every time.

    A resample may hold a single outcome class. Callers choose one of four
    explicit policies: *keep* it (the default here; the statistic is defined
    on every resample: kernel rates, PAV fits, Murphy scores); *avoid* it by
    stratifying on the class (``strata``, ``metrics.evaluate``'s default);
    *redraw* it (``accept`` returns ``False``; up to 100 consecutive draws,
    then ``RuntimeError(reject_msg)``; ``evaluate(stratify=False)``); or
    *skip* it in the caller's own loop (the monitor's slope CI).
    """
    for _ in range(n_boot):
        for _attempt in range(100):
            if strata is None:
                idx = rng.integers(0, n, n)
            else:
                idx = np.concatenate([s[rng.integers(0, len(s), len(s))] for s in strata])
            if accept is None or accept(idx):
                break
        else:
            raise RuntimeError(reject_msg)
        yield idx


def percentile_band(samples: object, a: float) -> tuple[np.ndarray, np.ndarray]:
    """Pointwise ``(a, 1 - a)`` quantiles of bootstrap ``samples`` along axis 0."""
    arr = np.asarray(samples, dtype=np.float64)
    return np.quantile(arr, a, axis=0), np.quantile(arr, 1.0 - a, axis=0)


def jeffreys_ppf(q: float, k: float, n: float) -> float:
    """Quantile ``q`` of the Jeffreys posterior ``Beta(k + 1/2, n - k + 1/2)``."""
    return beta_ppf(q, k + 0.5, n - k + 0.5)


def clopper_pearson_lower(q: float, k: float, n: float) -> float:
    """Clopper-Pearson bound ``Beta(k, n - k + 1)`` quantile ``q``; 0 when ``k == 0``."""
    return 0.0 if k == 0 else beta_ppf(q, float(k), n - k + 1.0)


def clopper_pearson_upper(q: float, k: float, n: float) -> float:
    """Clopper-Pearson bound ``Beta(k + 1, n - k)`` quantile ``q``; 1 when ``k == n``."""
    return 1.0 if k == n else beta_ppf(q, k + 1.0, float(n - k))
