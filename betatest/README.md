# Beta test: real tables from papers

Five public datasets, each run with a different method, to find edge cases.
Rerun everything with `.venv/bin/python betatest/run.py` (or name cases).

Each folder holds `data/` (the download), `config.json`, the puppet, `log.txt`
(CLI output), `report.html` / `report.json`, and `checks.txt` (targeted checks).
Keys and run records go to `betatest/.home/` (git-ignored).

## Datasets and methods

| Folder | Source | Shape | Method |
|---|---|---|---|
| `heart_failure` | Ahmad et al. 2017, *PLOS ONE*; Chicco & Jurman 2020, *BMC Med Inform Decis Mak* (UCI 519, CC BY 4.0) | 299 × 13 | joint, two renamed columns, Parquet out; plus a generalized-age variant |
| `penguins` | Gorman et al. 2014, *PLOS ONE* (palmerpenguins raw, CC0) | 344 × 17 | marginals, pseudonymized category, kept column, 1,000 rows (more than source), XLSX out |
| `pima` | Smith et al. 1988, *Proc. Symp. Comput. Appl. Med. Care* | 768 × 9 | shape, headerless file, zero codes detected automatically, every column renamed, TSV out |
| `breast_cancer` | Wolberg & Mangasarian 1990, *PNAS* (UCI) | 699 × 11 | joint, headerless `.data` file, `?` as missing, duplicate sample codes pseudonymized, no shuffling |
| `gse60450` | Fu et al. 2015, *Nat Cell Biol* (GEO GSE60450) | 27,179 genes × 12 samples | omics engine at shape level with the six sample groups, gzipped TSV in and out; plus a comparison of levels and groupings |

## Edge cases found, and fixes

| # | Found on | Problem | Fix |
|---|---|---|---|
| 1 | heart_failure | One stray `60.667` among whole-number ages made `age` a 3-decimal float. | A column is integer if at most 1% of values have a fractional part; `keep` still returns 60.667 exactly. `75.0`-style exports count as integers too. |
| 2 | penguins | `Species` ("Adelie Penguin (Pygoscelis adeliae)") and `Stage` were typed free text, so they would have become lorem ipsum. | Long strings that repeat (≤ 20 distinct values, or < 20% distinct) are categories. |
| 3 | pima | No header row: the first patient became the column names and was dropped. | A first row of only numbers (and missing markers) is data; columns are named `column_1…`. |
| 4 | breast_cancer | `.data` extension rejected. | Unknown extensions are read as delimited text when the file is text. |
| 5 | breast_cancer | `?` (UCI's missing marker) read as a value. | `?` added to the missing-value spellings. |
| 6 | breast_cancer | Duplicate header names collapse when read (`0,0` in a headerless first row). | Names are de-duplicated (`x`, `x.2`); blank names become `column_<i>`. |
| 7 | pima | Zeros mean "not measured" for glucose, blood pressure, skin, insulin and BMI. | New per-column `params.missing_values` (e.g. `["0"]`): fitted as missing, and **written back** as the same code in the puppet, so a pipeline learns to handle the zeros. |
| 8 | breast_cancer | 7-digit sample codes in a headerless file typed as integers, which would have been synthesized as numbers. | Mostly distinct integers of 5 or more digits are codes (pseudonymized). |
| 9 | breast_cancer | 11 numeric columns labeled "matrix, features along rows". | A matrix needs gene evidence or 50 or more numeric columns. |
| 10 | penguins | XLSX dates came back as `2009-03-29 00:00:00`. | XLSX read keeps dates as dates (date-only when all midnight); date-only columns are written as dates. |
| 11 | penguins | Individuals measured in several years (190 IDs / 344 rows) became 846 IDs / 1,000 rows. | Fresh and refilled IDs repeat like the real ones (each new ID gets a real ID's visit count). |
| 12 | **privacy** (found via 11) | Repeated-measures IDs (each patient 3×) were typed *categorical*, so "synthesize" would have emitted **real patient IDs**. | ID-named columns with ≥ 50 distinct values are IDs even when values repeat. |
| 13 | gse60450 | Entrez gene IDs (numeric) were pseudonymized. | Numeric, mostly distinct columns with a gene-like name are gene IDs (kept). |
| 14 | gse60450 | Zeros erased (34% real → 1% puppet); top count 2.9M → 12.5k. | Counts and heavily skewed non-negative columns are smoothed on a log1p scale; genes × samples matrices aren't clipped at the 1st/99th percentile (rows are genes, not people). Now 27% zeros, top count 2.6M. |
| 15 | breast_cancer | Joint mode lost associations between 1–10 scores (mean error 0.31): random tie-breaking on scales piled at 1 shrinks correlations. | Tied values are scored at their latent conditional mean, with the shrinkage corrected (as for categories). Error now 0.06. |
| 16 | breast_cancer | Kernel noise smeared discrete scales: 59% of values at 1 became 26%. | Integer columns with ≤ 20 distinct values get no kernel noise. Now 56%. |
| 17 | report | A single holdout split is noisy on small tables (sd 0.04 at 768 rows, 1.5× the binomial estimate), so Pima at *shape* level, which can't memorize, was flagged "review". | The holdout test is averaged over 5 splits (≤ 2,000 rows) or 3 (≤ 10,000), with the uncertainty taken from the observed spread. |

| 18 | pima | Missing-value codes had to be declared by hand. | Zero and sentinel codes are detected (`detect_missing_codes`): all five Pima columns found, none flagged in the other four datasets (GSE60450's genuine zero counts included). |
| 19 | gse60450 | Genes were treated as records, and the per-gene empirical distributions remembered samples. | Omics engine: negative binomial per gene, samples as records, report measured on samples (see below). |
| 20 | gse60450 | With groups of 2 replicates, group means *are* the samples: memorization 1.00 (Homer et al. 2008). Adding noise or coarsening the effects didn't help. | `shape` level shuffles gene parameters across genes: with the six groups, memorization 0.28 and sample–sample correlation 0.47 (real 0.47). Default under 100 samples (was 30; see 22); `make` warns about small groups at higher levels. |
| 21 | report | A random split can put a whole group in train, which looks like memorization. With 12 samples, 10 splits were too few (results swung 0.50–0.88). | Splits are stratified by group; up to 30 splits for small matrices; under 20 samples the report says the test has little power. |

| 22 | formats/gse1297 | 31 microarray samples at `marginals`: 0.68 memorization, flagged critical. | Shape default raised to under 100 samples. Later (24) the per-split shares turned out to swing 0–1, so 0.68 is not distinguishable from chance either way; it is now reported as "review". |
| 23 | formats/gse60450 | The GEO sample sheet's contact name, e-mail and phone were typed categorical and would have been copied into the puppet. A phone pattern also matched dates like 24.04.2021. | PII-named columns, e-mail and phone values are typed `id` (pseudonymized); phone detection runs after date detection. |
| 24 | report | 12 i.i.d. samples at `shape` came out "high risk" for one seed in four (63%). The 30 splits reuse the same samples, but the standard error treated them as independent. | The standard error counts at most n/4 splits; a share over 60% that small data can't confirm is "review", with an explanation. |
| 25 | formats/gse60450 | Counts named `MCL1-LA_BC2CTUACXX…`, metadata saying `Sample name: MCL1-LA`: no link found; once linked, `description` was scrambled as free text and no longer joined. | Prefix and "key: value" matching; every column repeating the key gets the same pseudonym of the key. |
| 26 | formats/pbmc3k | Sparse single cell (2,700 cells × 32,738 genes): 32–50 s. | Gamma–Poisson draws at rank 0, genes with zero mean skipped, chunked sampling: about 11 s, output stays sparse. |

Each fix has a regression test in `tests/` (104 tests).

## Formats (`formats/`)

Real public files run through the omics readers and writers: `pbmc3k_mtx`
(10x PBMC 3k, v1 Matrix Market tarball), `pbmc1k_h5` (10x PBMC 1k, v3 HDF5),
`gse1297_series` (GEO microarray series matrix, 31 samples × 22,283 probes,
normal model) and `gse60450_series` (metadata-only series matrix, opened as a
table and linked to the GSE60450 counts as a bundle: 12/12 samples matched,
joins verified on the puppets). Each folder holds `data/` and the puppet.

## Real-life-size test: SDTM study delivery

`sdtm_pilot/` runs a whole CDISC SDTM delivery (22 domains, 295K rows) and a 10× phase-3
version (2.9M rows, Windows-1252 CSVs in a zip) through the web interface's API, and checks
that the puppets join on USUBJID. See [sdtm_pilot/README.md](sdtm_pilot/README.md).

## Final results

| Dataset | Privacy | Memorization (0.5 = none) | Fidelity | Notes |
|---|---|---|---|---|
| heart_failure (joint) | review | 0.57 | faithful (0.95, assoc. error 0.04) | Time↔death −0.54 real, −0.54 puppet. Over 10 seeds joint averages 0.58 and marginals 0.51: joint on ~150 training rows memorizes a little, and the report correctly flags it. |
| penguins (marginals) | review | 0.52 | faithful (0.95) | "Review" comes from keeping `Species` verbatim, as configured. Island pseudonymized, IDs repeat ~1.8×, dates and column names intact. |
| pima (shape) | low risk | 0.50 | approximate (0.76), by design | 49% of insulin values are the `0` code in both; no blanks. |
| breast_cancer (joint) | low risk | 0.53 | faithful (0.98, assoc. error 0.06) | 24.8% of puppet rows equal a real row, but unseen real rows match each other 22.5% of the time on this coarse 1–10 data, so the baseline keeps this from being a false alarm. |
| gse60450 (omics, shape, 6 groups) | low risk | 0.28 (samples) | faithful (distribution r 1.00, mean–variance trend r 1.00) | Zeros 35% vs 34%; sample–sample correlation 0.47 vs 0.47; library sizes 19.7–25.1M vs 20.0–24.7M. `checks.txt` compares levels and groupings. |

## Still open

- **Gene identity vs privacy in small studies.** At `shape` a gene's values
  don't follow the real samples, so a pipeline can't recover known biology for
  a specific gene from the puppet. That is the price of safety under ~100
  samples; above that, `marginals` may pass the report.
- **Tiny tables at joint fidelity** (a few hundred rows) memorize slightly
  (heart failure: 0.57–0.58). Marginals is the safer default there.
- Loom output is tested only against our own reader: loompy doesn't build here.
- `Sample Number` in penguins (a per-study sequence number) is typed as an ID
  and pseudonymized. That is safe but arguably more than needed.
