"""Deprecated keyword names: warn, forward bit-identically, refuse old + new together."""

import dataclasses
import re

import numpy as np
import pytest

from probcal import corp_reliability, make_pd_portfolio
from probcal.monitor import CalibrationMonitor, moc_offset, moc_offset_from_counts

D = make_pd_portfolio(n=400, random_state=0)
Y, P = D.y, D.scores
G = np.where(P < np.median(P), "A", "B")


def _canon(x: object) -> object:
    """Bit-exact comparable form (timestamps dropped)."""
    if hasattr(x, "to_dict"):
        x = x.to_dict()
    if dataclasses.is_dataclass(x) and not isinstance(x, type):
        x = {f.name: getattr(x, f.name) for f in dataclasses.fields(x)}
    if isinstance(x, dict):
        return tuple(
            (k, _canon(v))
            for k, v in sorted(x.items())
            if "timestamp" not in k and not k.startswith("fitted_at")
        )
    if isinstance(x, list | tuple):
        return tuple(_canon(v) for v in x)
    if isinstance(x, np.ndarray):
        return (x.dtype.str, x.shape, x.tobytes())
    if isinstance(x, float):
        return x.hex()
    if isinstance(x, str):
        return re.sub(r"Generated [^<\n]* UTC", "", x)
    return repr(x)


def _monitor() -> CalibrationMonitor:
    mon = CalibrationMonitor()
    for k in range(2):
        mon.update(Y, P, label=f"b{k}")
    return mon


def _report(**kw: object) -> str:
    pytest.importorskip("matplotlib")
    from probcal.report import validation_report

    return validation_report(Y, P, n_boot=5, **kw)


def _mcb_dsc(**kw: object) -> np.ndarray:
    pytest.importorskip("matplotlib")
    import matplotlib.pyplot as plt

    from probcal.plots import plot_mcb_dsc

    ax = plot_mcb_dsc({"a": (Y, P), "b": (Y, np.sqrt(P))}, **kw)
    out = np.asarray(ax.collections[0].get_offsets())
    plt.close(ax.figure)
    return out


class _Scorecard:
    """Duck-typed scorecard: points affine in log-odds."""

    def predict_proba(self, X):
        p = np.asarray(X, dtype=float)[:, 0]
        return np.column_stack([1.0 - p, p])

    def score(self, X):
        p = np.asarray(X, dtype=float)[:, 0]
        return 600.0 - 20.0 * np.log(p / (1.0 - p))

    def table(self, style="detailed"):  # noqa: ARG002
        return {"Points": [600.0]}


def _scorecard(**kw: object) -> object:
    pytest.importorskip("optbinning")
    from probcal.integrations.optbinning import calibrate_scorecard

    cs = calibrate_scorecard(_Scorecard(), **kw)
    return (cs.calibrator_, cs.points_affine_coeffs_)


CASES = {
    "validation_report": (_report, {"seed": 7}, {"random_state": 7}),
    "corp_reliability": (
        lambda **kw: corp_reliability(Y, P, **kw),
        {"n_resamples": 10},
        {"n_boot": 10},
    ),
    "moc_offset": (lambda **kw: moc_offset(_monitor(), **kw), {"level": 0.8}, {"confidence": 0.8}),
    "moc_offset_from_counts": (
        lambda **kw: moc_offset_from_counts(Y, P, **kw),
        {"level": 0.8},
        {"confidence": 0.8},
    ),
    "CalibrationMonitor.update": (
        lambda **kw: CalibrationMonitor(grades=("A", "B")).update(Y, P, **kw),
        {"grade": G},
        {"grades": G},
    ),
    "plot_mcb_dsc": (_mcb_dsc, {"score": "log_loss"}, {"scoring": "log_loss"}),
    "calibrate_scorecard": (
        _scorecard,
        {"X_cal": P[:, None], "y_cal": Y},
        {"X": P[:, None], "y": Y},
    ),
}


@pytest.mark.parametrize("name", list(CASES))
def test_renamed_kwargs(name: str) -> None:
    fn, old, new = CASES[name]
    expected = _canon(fn(**new))
    with pytest.warns(DeprecationWarning) as rec:
        got = _canon(fn(**old))
    assert got == expected
    assert {str(w.message) for w in rec} == {
        f"{o} is deprecated, use {n}; it will be removed in 0.5.0"
        for o, n in zip(old, new, strict=True)
    }
    assert {w.filename for w in rec} == {__file__}  # stacklevel points at the caller
    first_old, first_new = next(iter(old)), next(iter(new))
    both = {**new, first_old: old[first_old]}
    with pytest.raises(TypeError, match=f"{first_old!r} .*{first_new!r}"):
        fn(**both)
