import json

import numpy as np
import pandas as pd

from sockpuppet.engine import default_config, make_puppet
from sockpuppet.report import build_report, nearest, render_html, summary_text

KEY = b"k" * 32
STRING = pd.StringDtype("pyarrow")


def table(n=1500, seed=0):
    rng = np.random.default_rng(seed)
    age = rng.integers(20, 90, n)
    return pd.DataFrame({
        "patient_id": [f"P{i:05d}" for i in range(n)],
        "age": age.astype(str),
        "fev1": np.round(5 - 0.04 * age + rng.normal(0, 0.4, n), 2).astype(str),
        "crp": np.round(rng.lognormal(1, 1, n), 2).astype(str),
        "smoker": np.where(rng.random(n) < (age - 20) / 100, "yes", "no"),
        "site": rng.choice(["basel", "bern", "zurich", "geneva"], n),
    }).astype(STRING)


def report_for(df, config):
    puppet = make_puppet(df, config, KEY).puppet
    return build_report(df, puppet, config, KEY)


def test_nearest_matches_brute_force():
    rng = np.random.default_rng(0)
    a, b = rng.random((50, 4)), rng.random((80, 4))
    d, i = nearest(a, b, chunk=7)
    brute = np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(-1))
    assert np.array_equal(i, brute.argmin(1)) and np.allclose(d, brute.min(1))


def test_synthetic_puppet_is_low_risk_and_faithful():
    df = table()
    config, _ = default_config(df, fidelity="joint")
    rep = report_for(df, config)
    assert rep["privacy"]["status"] == "good", summary_text(rep)
    mem = rep["privacy"]["evaluation"]["memorization"]["closer_to_train_share"]
    assert 0.4 < mem < 0.6
    assert rep["fidelity"]["column_status"] == "good"
    assert rep["fidelity"]["associations"]["status"] == "good"
    json.dumps(rep)  # serializable


def test_copying_puppet_is_flagged():
    """Keeping every column without shuffling reproduces the source rows: must be caught."""
    df = table()
    config, _ = default_config(df, fidelity="marginals")
    for spec in config.columns:
        spec.action = "keep" if spec.type != "id" else "pseudonymize"
    config.shuffle_real_columns = False
    rep = report_for(df, config)
    ev = rep["privacy"]["evaluation"]
    assert ev["memorization"]["closer_to_train_share"] > 0.9
    assert ev["memorization"]["status"] == "critical"
    assert ev["exact_copies"]["status"] == "critical"
    assert ev["unique_copies"]["status"] == "critical"
    assert rep["privacy"]["status"] == "critical"
    assert rep["privacy"]["puppet_copies"]["copies"] == len(df)


def test_marginals_report_says_associations_not_kept():
    df = table()
    config, _ = default_config(df, fidelity="marginals")
    rep = report_for(df, config)
    assert rep["fidelity"]["associations"]["status"] == "info"
    assert "by design" in summary_text(rep)


def test_kept_identifier_is_critical():
    df = table()
    config, _ = default_config(df)
    config.column("patient_id").action = "keep"
    rep = report_for(df, config)
    assert any(c["name"] == "Real identifiers kept" and c["status"] == "critical" for c in rep["privacy"]["checks"])


def test_generalized_columns_compare_on_same_bins():
    df = table()
    config, _ = default_config(df)
    config.column("age").action = "generalize"
    rep = report_for(df, config)
    age = next(c for c in rep["fidelity"]["columns"] if c["column"] == "age")
    assert age["distance"] < 0.05


def test_html_renders(patients):
    config, _ = default_config(patients, fidelity="joint")
    rep = report_for(patients.astype(STRING), config)
    page = render_html(rep, "patients.csv")
    assert page.startswith("<!doctype html>") and "prefers-color-scheme: dark" in page
    assert page.count("<svg") >= 3


def test_tiny_table_skips_holdout():
    df = table(n=12)
    config, _ = default_config(df)
    rep = report_for(df, config)
    assert "skipped" in rep["privacy"]["evaluation"]


def test_memorization_metric_unbiased_in_high_dimensions(monkeypatch):
    """A puppet that never saw the training rows must score ~0.5, even with many
    columns and few rows (a train-fitted encoding scored 0.73 here)."""
    import sockpuppet.report as report

    rng = np.random.default_rng(1)
    n, p = 120, 2000
    base = rng.gamma(2, 50, p)
    draw = lambda k: rng.poisson(base[None, :] * rng.lognormal(0, .3, (k, 1)))  # noqa: E731
    real = pd.DataFrame(draw(n), columns=[f"g{j}" for j in range(p)]).astype(str).astype(STRING)
    oracle = draw(n // 2).astype(float)
    for j in range(p):
        oracle[:, j] = rng.permutation(oracle[:, j])
    oracle_df = pd.DataFrame(oracle, columns=real.columns)
    config, _ = default_config(real)

    class Fake:
        puppet = oracle_df
    monkeypatch.setattr(report, "make_puppet", lambda *a, **k: Fake())
    ev = report.holdout_evaluation(real, config, KEY, report._comparable_specs(config), np.random.default_rng(0))
    assert 0.35 < ev["memorization"]["closer_to_train_share"] < 0.65


def test_a_puppet_of_repeated_rows_is_not_called_memorization():
    from sockpuppet.report import _effective_rows

    x = np.vstack([np.zeros((900, 3)), np.random.default_rng(0).random((100, 3))])
    assert 1.2 < _effective_rows(x) < 1.3
    assert _effective_rows(np.random.default_rng(1).random((500, 3))) > 499
