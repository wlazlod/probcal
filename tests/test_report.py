"""Tests for probcal.report.validation_report."""

import importlib.util
import re
import subprocess
import sys
import time

import numpy as np
import pytest

from probcal import BetaCalibrator, make_pd_portfolio
from probcal.monitor import CalibrationMonitor
from probcal.report import validation_report

HAS_MPL = importlib.util.find_spec("matplotlib") is not None

_TIMESTAMP_RE = re.compile(r"^.*Generated .* UTC.*$", re.MULTILINE)


def _portfolio(n: int = 600, random_state: int = 7):
    d = make_pd_portfolio(n=n, random_state=random_state)
    cal = BetaCalibrator().fit(d.scores, d.y)
    p = cal.predict_proba(d.scores)
    return d.y, p, cal


def _grades(p: np.ndarray) -> np.ndarray:
    names = np.array(["G1", "G2", "G3"])
    return names[np.searchsorted([0.01, 0.05], p)]


def _monitor(y: np.ndarray, p: np.ndarray) -> CalibrationMonitor:
    mon = CalibrationMonitor()
    for k in range(4):
        sl = slice(k * len(y) // 4, (k + 1) * len(y) // 4)
        mon.update(y[sl], p[sl], label=f"batch-{k}")
    return mon


def _strip_timestamp(text: str) -> str:
    return _TIMESTAMP_RE.sub("", text)


@pytest.mark.skipif(not HAS_MPL, reason="matplotlib not installed")
def test_all_sections_present() -> None:
    y, p, cal = _portfolio()
    grades = _grades(p)
    by = np.where(p < 0.02, "low", "high")
    mon = _monitor(y, p)

    start = time.monotonic()
    html = validation_report(
        y, p, calibrator=cal, monitor=mon, grades=grades, by=by, n_boot=30, random_state=42
    )
    elapsed = time.monotonic() - start

    assert "Portfolio summary" in html
    assert "Reliability" in html
    assert "Metric report" in html
    assert "CORP decomposition" in html
    assert "Rating grades" in html
    assert "Grouped evaluation" in html
    assert "Calibration monitoring" in html
    assert "Appendix: calibrator" in html
    assert "data:image/png;base64," in html
    assert "http" not in html
    assert "<script" not in html
    assert elapsed < 10.0, f"all-sections report took {elapsed:.1f}s; mark this test slow"


@pytest.mark.skipif(not HAS_MPL, reason="matplotlib not installed")
def test_minimal_report_omits_optional_sections(tmp_path) -> None:
    y, p, _ = _portfolio()
    out = tmp_path / "report.html"
    html = validation_report(y, p, n_boot=20, random_state=42, path=out)
    assert out.read_text(encoding="utf-8") == html
    assert html.startswith("<!doctype html>")

    assert "Portfolio summary" in html
    assert "Reliability" in html
    assert "Metric report" in html
    assert "CORP decomposition" in html
    assert "Rating grades" not in html
    assert "Grouped evaluation" not in html
    assert "Calibration monitoring" not in html
    assert "Appendix: calibrator" not in html
    assert "http" not in html
    assert "<script" not in html


@pytest.mark.skipif(not HAS_MPL, reason="matplotlib not installed")
def test_same_seed_is_byte_identical_after_stripping_timestamp() -> None:
    y, p, cal = _portfolio()
    mon = _monitor(y, p)
    kwargs = dict(y=y, p=p, calibrator=cal, monitor=mon, n_boot=20, random_state=42)

    first = validation_report(**kwargs)
    second = validation_report(**kwargs)

    # Two builds can straddle a second boundary or not — don't assume the
    # timestamp line differs, just that each report has exactly one (the
    # "Generated ... UTC" text is embedded inline, not anchored to column 0).
    assert len(re.findall(r"Generated [^\n]*UTC", first)) == 1
    assert len(re.findall(r"Generated [^\n]*UTC", second)) == 1
    assert _strip_timestamp(first) == _strip_timestamp(second)


def test_missing_matplotlib_raises_helpful_error(monkeypatch: pytest.MonkeyPatch) -> None:
    import probcal._plots_common as plots_common

    monkeypatch.setattr(plots_common, "_HAS_MPL", False)
    y, p, _ = _portfolio(n=100)
    with pytest.raises(ImportError, match=r"probcal\[viz\]"):
        validation_report(y, p, n_boot=10)


@pytest.mark.skipif(not HAS_MPL, reason="matplotlib not installed")
def test_markdown_writes_figures_and_has_no_data_uri(tmp_path) -> None:
    y, p, cal = _portfolio()
    grades = _grades(p)
    out = tmp_path / "report.md"
    with pytest.raises(ValueError, match="markdown"):
        validation_report(y, p, format="markdown", n_boot=10)  # markdown needs a path

    text = validation_report(
        y, p, calibrator=cal, grades=grades, path=out, format="markdown", n_boot=20, random_state=1
    )

    assert out.read_text(encoding="utf-8") == text
    assert "data:image" not in text
    fig_dir = tmp_path / "report_figures"
    assert fig_dir.is_dir()
    pngs = sorted(f.name for f in fig_dir.glob("*.png"))
    assert "reliability_corp.png" in pngs
    assert "reliability_kernel.png" in pngs
    assert "grade_backtest.png" in pngs
    assert "report_figures/reliability_corp.png" in text


def test_import_report_module_stays_matplotlib_free() -> None:
    code = (
        "import sys, probcal.report\nassert 'matplotlib' not in sys.modules, sorted(sys.modules)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr


def _gfm_cells(line: str) -> list:
    """Split one GFM table row on unescaped ``|`` (``\\|`` is a literal pipe)."""
    parts = re.split(r"(?<!\\)\|", line)
    return parts[1:-1]


@pytest.mark.skipif(not HAS_MPL, reason="matplotlib not installed")
def test_html_escapes_malicious_grade_and_group_labels() -> None:
    y, p, _ = _portfolio(n=400)
    n = len(y)
    evil = "<img src=x onerror=alert(1)>"
    labels = np.where(np.arange(n) % 2 == 0, evil, "A&B")

    html = validation_report(
        y, p, grades=labels, by=labels, n_boot=15, random_state=3, title="Cost $5 <b>bold</b>"
    )
    assert "Cost $5 &lt;b&gt;bold&lt;/b&gt;" in html
    assert "<b>bold</b>" not in html

    assert evil not in html
    assert "&lt;img src=x onerror=alert(1)&gt;" in html
    assert "A&amp;B" in html
    assert "<script" not in html


@pytest.mark.skipif(not HAS_MPL, reason="matplotlib not installed")
def test_markdown_table_survives_pipe_in_group_label(tmp_path) -> None:
    y, p, _ = _portfolio(n=400)
    n = len(y)
    by = np.where(np.arange(n) % 2 == 0, "a|b", "c|d")
    out = tmp_path / "report.md"

    text = validation_report(y, p, by=by, path=out, format="markdown", n_boot=15, random_state=2)

    section = text.split("## Grouped evaluation", 1)[1]
    lines = [ln for ln in section.splitlines() if ln.startswith("| ")]
    assert lines, "grouped evaluation table not found"
    header_cols = len(_gfm_cells(lines[0]))
    assert header_cols == 5
    body_lines = [ln for ln in lines[1:] if set(ln.replace("|", "").strip()) - {"-"}]
    assert body_lines
    for ln in body_lines:
        assert len(_gfm_cells(ln)) == header_cols, ln
    assert "a\\|b" in text
    assert "c\\|d" in text


# ---------------------------------------------------------------- 0.3.4 fixes


@pytest.mark.parametrize(
    ("y_bad", "p_bad", "match"),
    [
        (None, "matrix", "two-column"),
        ("nonbinary", None, "binary"),
        (None, "short", "equal length"),
        (None, "range", r"\[0, 1\]"),
    ],
)
def test_inputs_validated_once_at_entry(y_bad, p_bad, match) -> None:
    # OFF-15: an (n, 2) matrix or a non-binary y crashed deep in a section.
    y, p, _ = _portfolio(200)
    if p_bad == "matrix":
        p = np.column_stack([p, p])  # rows do not sum to 1
    elif p_bad == "short":
        p = p[:-1]
    elif p_bad == "range":
        p = p * 3.0
    if y_bad == "nonbinary":
        y = y * 2.0
    with pytest.raises(ValueError, match=match):
        validation_report(y, p, n_boot=5)


@pytest.mark.skipif(not HAS_MPL, reason="matplotlib not installed")
def test_predict_proba_matrix_accepted() -> None:
    y, p, _ = _portfolio(300)
    html = validation_report(y, np.column_stack([1.0 - p, p]), n_boot=5)
    assert "Metric report" in html


@pytest.mark.skipif(not HAS_MPL, reason="matplotlib not installed")
def test_backtest_follows_the_numeric_grade_order() -> None:
    # OFF-5: the Jeffreys table sorted labels lexicographically ("10" < "2").
    y, p, _ = _portfolio(1200)
    edges = np.quantile(p, np.linspace(0, 1, 12)[1:-1])
    grades = (np.searchsorted(edges, p) + 1).astype(str)  # "1".."11", by risk
    html = validation_report(y, p, grades=grades, n_boot=5)
    section = html.split("Per-grade backtest (Jeffreys)")[1].split("Pluto-Tasche")[0]
    rows = re.findall(r"<tr><td>([^<]+)</td>", section)
    assert rows == [str(i) for i in range(1, 12)]


@pytest.mark.skipif(not HAS_MPL, reason="matplotlib not installed")
def test_report_explains_merged_jeffreys_bands(tmp_path) -> None:
    rng = np.random.default_rng(0)
    p = np.r_[np.full(400, 0.01), np.full(400, 0.05), np.full(400, 0.2)]
    grades = np.repeat(np.array(["A", "B", "C"]), 400)
    # Grade A defaults far above its PD, grade B never: B's own bound falls below A's.
    y = np.r_[(np.arange(400) < 40).astype(float), np.zeros(400), (rng.random(400) < 0.2) * 1.0]
    with pytest.warns(UserWarning, match="merged"):
        validation_report(y, p, grades=grades, n_boot=10, format="markdown", path=tmp_path / "r.md")
    text = (tmp_path / "r.md").read_text()
    assert "A+B" in text
    assert "Merged bands (A+B)" in text
