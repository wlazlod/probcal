"""Tests for probcal.vennabers: IVAP and CVAP."""

import numpy as np
import pytest

from probcal.vennabers import CrossVennAbersCalibrator, VennAbersCalibrator

RNG = np.random.default_rng(29)
GRID = np.linspace(0.01, 0.99, 60)


def _sample(n: int = 600) -> tuple[np.ndarray, np.ndarray]:
    s = RNG.uniform(0.01, 0.99, n)
    y = (RNG.random(n) < s).astype(float)
    return s, y


def test_interval_orders_and_bounds() -> None:
    cal = VennAbersCalibrator().fit(*_sample())
    intervals = cal.predict_interval(GRID)
    p0, p1 = intervals[:, 0], intervals[:, 1]
    assert intervals.shape == (len(GRID), 2)
    assert np.all(p0 <= p1 + 1e-12)
    # Two-fit tail protection: never an infinitely confident 0 or 1.
    assert np.all(p1 > 0.0)
    assert np.all(p0 < 1.0)


def test_scalar_inside_interval_and_monotone() -> None:
    cal = VennAbersCalibrator().fit(*_sample())
    p = cal.predict_proba(GRID)
    intervals = cal.predict_interval(GRID)
    assert np.all(p >= intervals[:, 0] - 1e-12)
    assert np.all(p <= intervals[:, 1] + 1e-12)
    assert np.all(np.diff(p) >= -1e-10)


def test_cvap_reproducible_and_monotone() -> None:
    s, y = _sample(500)
    p_a = CrossVennAbersCalibrator(cv=5, random_state=1).fit(s, y).predict_proba(GRID)
    p_b = CrossVennAbersCalibrator(cv=5, random_state=1).fit(s, y).predict_proba(GRID)
    np.testing.assert_allclose(p_a, p_b)
    assert np.all(np.diff(p_a) >= -1e-10)
    env = CrossVennAbersCalibrator(cv=5, random_state=1).fit(s, y).predict_interval(GRID)
    assert np.all(p_a >= env[:, 0] - 1e-9)
    assert np.all(p_a <= env[:, 1] + 1e-9)


# ---------------------------------------------------------------- 0.3.4 regressions


def test_ivap_state_drops_unused_labels_and_weights() -> None:
    """CAL-23: only the distinct scores and the two tables are serialized."""
    cal = VennAbersCalibrator().fit(*_sample(200))
    state = cal.to_dict()["state"]
    assert set(state) == {"scores_", "F0_", "F1_", "ties_pooled_"}
    again = VennAbersCalibrator.from_json(cal.to_json())
    np.testing.assert_array_equal(again.predict_interval(GRID), cal.predict_interval(GRID))


def test_cvap_public_state() -> None:
    cal = CrossVennAbersCalibrator(cv=3).fit(*_sample(300))
    assert len(cal.ivaps_) == 3
    assert set(cal.to_dict()["state"]) == {"ivaps_"}


@pytest.mark.parametrize("cls", [VennAbersCalibrator, CrossVennAbersCalibrator])
def test_weight_absorbed_by_cumulative_sum(cls: type) -> None:
    # Regression: a weight lost in the cumulative sum made a zero-width step
    # and the hull sweep divided by zero. A negligible absorbed weight is merged
    # into its neighbour; the IVAP fit then matches the fit without that point
    # (CVAP folds depend on the rows, so it gets the finiteness check only).
    rng = np.random.default_rng(1)
    p = np.r_[0.1, 0.2, rng.uniform(0.3, 0.9, 40)]
    y = np.r_[0.0, 1.0, (rng.random(40) < p[2:]).astype(float)]
    w = np.r_[1e8, 1e-9, np.ones(40)]
    out = cls().fit(p, y, sample_weight=w).predict_interval(p)
    assert np.all(np.isfinite(out)) and np.all((out >= 0) & (out <= 1))
    if cls is VennAbersCalibrator:
        ref = cls().fit(np.delete(p, 1), np.delete(y, 1), sample_weight=np.delete(w, 1))
        np.testing.assert_allclose(out, ref.predict_interval(p), atol=1e-8)


def test_weight_absorbed_matches_exact_pav() -> None:
    # Exact (rational-arithmetic PAV) intervals for w = [1e8, 1e-9, 1, 1].
    cal = VennAbersCalibrator().fit(
        [0.1, 0.2, 0.3, 0.4], [0, 1, 0, 1], sample_weight=[1e8, 1e-9, 1, 1]
    )
    got = cal.predict_interval([0.15, 0.25, 0.45])
    np.testing.assert_allclose(got[:, 0], [0.0, 0.0, 0.5], atol=1e-8)
    np.testing.assert_allclose(got[:, 1], [0.5, 0.5, 1.0], atol=1e-8)


@pytest.mark.parametrize("w0", [1e16, 3e16])
@pytest.mark.parametrize("cls", [VennAbersCalibrator, CrossVennAbersCalibrator])
def test_huge_weight_beyond_float64_raises(cls: type, w0: float) -> None:
    # Regression: a huge weight absorbed ordinary ones and the fit was silently
    # wrong (p1 = [1, 1, 1] against the exact [2/3, 2/3, 1] for the IVAP case).
    rng = np.random.default_rng(1)
    p = np.r_[0.1, rng.uniform(0.2, 0.9, 40)]
    y = np.r_[0.0, (rng.random(40) < p[1:]).astype(float)]
    w = np.r_[w0, np.ones(40)]
    with pytest.raises(ValueError, match="exceeds float64 precision"):
        cls().fit(p, y, sample_weight=w)


def test_huge_weight_small_example_raises() -> None:
    with pytest.raises(ValueError, match="exceeds float64 precision"):
        VennAbersCalibrator().fit([0.1, 0.2, 0.3, 0.4], [0, 1, 0, 1], sample_weight=[1e16, 1, 1, 1])
    # Not absorbed but rounded (1e16 + 3 is not representable): also refused.
    with pytest.raises(ValueError, match="exceeds float64 precision"):
        VennAbersCalibrator().fit([0.1, 0.2, 0.3, 0.4], [0, 1, 0, 1], sample_weight=[1e16, 3, 1, 1])
