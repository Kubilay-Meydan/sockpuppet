import numpy as np
import pandas as pd

from sockpuppet.infer import infer_column, infer_table


def col(values, name="x"):
    return pd.Series(values, name=name, dtype=object)


def test_patient_table_types(patients):
    specs, layout = infer_table(patients)
    types = {s.name: s.type for s in specs}
    assert layout == {"kind": "table"}
    assert types == {
        "patient_id": "id",
        "age": "integer",
        "bmi": "continuous",
        "sex": "categorical",
        "diagnosis": "categorical",
        "stage": "categorical",
        "visit_date": "date",
        "n_relapses": "count",
        "notes": "text",
    }
    by_name = {s.name: s for s in specs}
    assert by_name["bmi"].params["decimals"] == 1
    assert by_name["visit_date"].params["date_format"] == "%d.%m.%Y"
    assert by_name["patient_id"].action == "pseudonymize"


def test_numeric_id_by_name_hint():
    assert infer_column(col([str(1000 + i * 7) for i in range(30)], "subject_id")).type == "id"


def test_row_index_column_is_id():
    assert infer_column(col([str(i) for i in range(50)], "Unnamed: 0")).type == "id"


def test_ensembl_ids_are_gene_ids():
    vals = [f"ENSG{i:011d}" for i in range(20)]
    spec = infer_column(col(vals, "feature"))
    assert spec.type == "gene_id" and spec.action == "keep"


def test_empty_column():
    assert infer_column(col([None, None], "blank")).type == "empty"


def test_iso_datetime():
    spec = infer_column(col(["2021-03-04 10:11:12", "2022-05-06 01:02:03"], "ts"))
    assert spec.type == "date" and spec.params["date_format"] == "%Y-%m-%d %H:%M:%S"


def test_gene_by_sample_matrix_layout():
    rng = np.random.default_rng(0)
    genes = ["TP53", "BRCA1", "EGFR", "MYC", "KRAS", "PTEN", "CDK2", "GAPDH", "ACTB", "SOX2",
             "NANOG", "PAX6", "CD4", "CD8A", "FOXP3"]
    data = {"": genes}
    for j in range(12):
        data[f"S{j}"] = rng.poisson(20, len(genes)).astype(str)
    df = pd.DataFrame(data).astype(object)
    specs, layout = infer_table(df)
    assert layout["kind"] == "matrix" and layout["features_axis"] == "rows"
    assert specs[0].type == "gene_id"


def test_stray_decimal_keeps_integer_type():
    # Heart failure dataset: 298 whole-number ages and one 60.667.
    vals = [str(40 + i % 55) for i in range(298)] + ["60.667"]
    assert infer_column(col(vals, "age")).type == "integer"
    assert infer_column(col([f"{40 + i % 55}.0" for i in range(100)], "age")).type == "integer"
    many = [str(40 + i % 55) for i in range(90)] + [f"{i}.5" for i in range(10)]
    assert infer_column(col(many, "score")).type == "continuous"


def test_long_repeated_strings_are_categories():
    species = ["Adelie Penguin (Pygoscelis adeliae)", "Gentoo penguin (Pygoscelis papua)",
               "Chinstrap penguin (Pygoscelis antarctica)"] * 100
    assert infer_column(col(species, "Species")).type == "categorical"
    notes = [f"patient reported mild symptoms after visit {i}" for i in range(100)]
    assert infer_column(col(notes, "notes")).type == "text"


def test_repeated_patient_ids_are_ids_not_categories():
    ids = [f"P{i:04d}" for i in range(100) for _ in range(3)]
    assert infer_column(col(ids, "patient_id")).type == "id"
    nums = [str(500000 + i) for i in range(100) for _ in range(3)]
    assert infer_column(col(nums, "subject")).type == "id"


def test_detects_zero_and_sentinel_missing_codes():
    from sockpuppet.infer import detect_missing_codes
    rng = np.random.default_rng(0)
    insulin = np.where(rng.random(500) < 0.45, 0, rng.integers(14, 800, 500)).astype(float)
    assert detect_missing_codes(insulin) == ["0"]
    counts = rng.poisson(2, 500).astype(float)  # real zeros: 0, 1, 2, ...
    assert detect_missing_codes(counts) == []
    age = np.where(rng.random(500) < 0.03, -9, rng.integers(20, 90, 500)).astype(float)
    assert detect_missing_codes(age) == ["-9"]
    score = np.where(rng.random(500) < 0.02, 999, rng.integers(0, 100, 500)).astype(float)
    assert detect_missing_codes(score) == ["999"]
    glucose = col([str(v) for v in np.where(rng.random(500) < 0.01, 0, rng.integers(44, 200, 500))], "column_2")
    spec = infer_column(glucose)
    assert spec.type == "integer" and spec.params["missing_values"] == ["0"]


def test_personal_details_are_pseudonymized_even_when_constant():
    """GEO metadata repeats the submitter's name, email and phone on every row."""
    assert infer_column(col(["Jane Smith"] * 12, "contact_name")).type == "id"
    assert infer_column(col(["jane@uni.org"] * 6 + ["bob@lab.ch"] * 6, "who")).type == "id"
    assert infer_column(col(["+41 61 555 01 23"] * 12, "tel")).type == "id"
    assert infer_column(col(["24.04.2021", "13.05.2022"] * 6, "visit_date")).type == "date"
    assert infer_column(col(["4051"] * 12, "contact_zip")).type == "id"
