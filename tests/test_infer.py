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
