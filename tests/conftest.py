import numpy as np
import pandas as pd
import pytest


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch):
    home = tmp_path / "sockpuppet-home"
    monkeypatch.setenv("SOCKPUPPET_HOME", str(home))
    return home


@pytest.fixture
def patients() -> pd.DataFrame:
    """Fake patient metadata, already in the all-text form read_table returns."""
    rng = np.random.default_rng(42)
    n = 200
    df = pd.DataFrame({
        "patient_id": [f"PT-{i:05d}" for i in rng.permutation(n) + 1],
        "age": rng.integers(18, 90, n).astype(str),
        "bmi": np.round(rng.normal(25, 4, n), 1).astype(str),
        "sex": rng.choice(["F", "M"], n),
        "diagnosis": rng.choice(["asthma", "copd", "healthy"], n).astype(object),
        "stage": rng.integers(1, 5, n).astype(str),
        "visit_date": pd.to_datetime("2020-01-01")
        + pd.to_timedelta(rng.integers(0, 1000, n), unit="D"),
        "n_relapses": rng.poisson(3.0, n).astype(str),
        "notes": [f"patient reported mild symptoms after visit {i}" for i in range(n)],
    })
    df["visit_date"] = df["visit_date"].dt.strftime("%d.%m.%Y")
    df.loc[0, "diagnosis"] = "creutzfeldt-jakob"  # the one rare, identifying diagnosis
    df.loc[rng.choice(n, 20, replace=False), "bmi"] = None
    return df.astype(object).where(df.notna(), None)
