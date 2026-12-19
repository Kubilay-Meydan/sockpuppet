# Sock Puppet

Make a stand-in ("puppet") for a sensitive table, with the same schema, types,
missingness, value ranges, ID formats and category levels, so an AI (or a
collaborator) can build a pipeline against it without seeing real data. Every
puppet comes with a privacy and fidelity report.

MIT licensed. Dependencies are permissive only (numpy, pandas, scipy: BSD;
pyarrow: Apache-2.0).

## Install

```sh
uv venv && uv pip install -e ".[dev]"   # or: pip install -e ".[excel]"
```

## Use

```sh
sockpuppet inspect patients.csv                 # inferred types + default actions
sockpuppet init patients.csv -o patients.json   # editable config
sockpuppet make patients.csv -c patients.json   # -> patients.puppet.csv + report
sockpuppet make patients.xlsx --fidelity joint --rows 50 --seed 1
sockpuppet make cells.h5ad --groups condition --format mtx   # omics file, other output format
sockpuppet bundle counts.tsv GSE60450_series_matrix.txt -o study.zip --groups immunophenotype
sockpuppet reveal QX-00948                      # puppet ID -> real ID (needs the local key)
sockpuppet ui                                   # local web interface
```

Or use the web interface:

```sh
sockpuppet ui            # opens http://127.0.0.1:8765 in your browser
```

Drop a table on the page (or use **Create table** to describe columns and get
made-up rows). The preview shows every column with its type, action, rename
field and detected missing-value codes; tick several columns to change them
together. Pick a fidelity level, press **Make puppet**, compare Real and
Puppet, read the privacy verdict, open the full report and download the
puppet. Socki, the sock at the bottom, explains each choice as you make it
(click him for tips).

The UI runs only on 127.0.0.1, loads nothing from the internet, requires a
per-session token on every request and refuses other host names. Uploads sit in
a private temporary folder deleted when the server stops; keys, mappings and
reports are saved in `~/.sockpuppet` exactly as with `make`.

Omics files open in their own mode: model (counts, continuous, fractions),
number of puppet samples, factors for joint level, whether feature annotations
are kept, and sample groups (none, a sample-table column, a part of the sample
names, or typed per sample), with tabs for samples, features and the sample
table. Drop several files or a folder and they open as a **bundle**: Sock Puppet
links them by shared sample names and makes all the puppets consistently (see
below). The menu at the top right changes with what is open: conversions
between table and matrix, group helpers, adding or removing bundle files, and
exporting or importing the settings as JSON.

### Formats

| kind | read | write |
|---|---|---|
| tables | CSV, TSV, TXT (delimiter sniffed, `##` comment lines skipped, `#header` lines used; UTF-8, or Windows-1252/Latin-1 when that's what the file is), optionally gzipped; XLSX; Parquet; Feather/Arrow IPC; JSON lines; MAF | the same |
| SAS | SAS transport `.xpt` (CDISC SDTM/ADaM deliveries) and `.sas7bdat` | read only; puppets are written as CSV (or another table format) |
| expression | GCT 1.2/1.3; GEO series matrix (`!Sample_` metadata becomes the sample table; a metadata-only file opens as a table); featureCounts | the same |
| single cell | 10x Matrix Market (folder, `.zip` or `.tar.gz`, v2 and v3); 10x HDF5 (v2, v3); AnnData `.h5ad` (dense, CSR, CSC; categorical and nullable columns); Loom | the same |
| per-sample files | HTSeq-count, Salmon `quant.sf`, kallisto `abundance.tsv`, RSEM `.results`, merged into one matrix (several files or one archive) | a zip of per-sample files |

HDF5 formats need `pip install 'sockpuppet[omics]'` (h5py). VCF/BCF files
are refused with an explanation: genotypes need a different model. Every
format round-trips in the tests; h5ad files written by anndata 0.13 are read,
and ours open in anndata. Tested on public data: 10x PBMC 3k (v1 tarball), PBMC
1k (v3 HDF5), GEO GSE1297 (microarray series matrix) and GSE60450.

### Bundles (multi-omics)

`sockpuppet bundle` (or dropping several files on the UI) opens matrices and
tables together and links a matrix's samples to the table column that names
them: exact names, or a key at a name boundary (`MCL1-LA` in the table,
`MCL1-LA_BC2CTUACXX_GATCAG_L001` in the matrix; `Sample name: MCL1-LA` also
matches). Linked samples get the same pseudonym in every puppet, built from
the pseudonym of the key, so the puppets join exactly as the real files do.
That includes every table column repeating the key, such as GEO's `title`
and `description`. With `--groups COLUMN` the matrix groups come from that
metadata column, which is kept next to its samples so the files agree. The
output is one zip with all puppets and a README; reports stay local.

**Sets of related tables** (for example CDISC SDTM domains: DM, AE, LB, VS...)
open the same way, from several files, a folder or one zip. ID columns that appear
in several tables with overlapping values (`USUBJID`) are listed as joins and
pseudonymized in every table with the same key, so each real ID gets the same fake
ID in every puppet. A file that can't be read (an empty domain, a `define.xml`) is
left out with the reason; the others still open.

In the web interface, **Side by side** shows the real and puppet previews next to
each other with the same columns in the same order and width, scrolling together.
The grey line under each column's action says what will happen to it (for
categories: the real labels are kept and drawn by frequency; hover for details).
The fidelity control is a slider from **Safest** (Shape) to **Most realistic**
(Joint). The level recommended for the file has a dashed ring; its **?** says why
(Marginals for tables; Shape for omics data under about 100 samples). Hovering a
level plays a short animation of how it works.

Personal columns (names of contacts, e-mail addresses, phone numbers, postal
addresses), common in GEO sample sheets, are typed `id` and pseudonymized,
never copied as categories.

## Fidelity levels

| level       | numbers / dates | categories | between columns |
|-------------|-----------------|------------|-----------------|
| `shape`     | uniform within the 1st–99th percentile | uniform over levels | nothing |
| `marginals` | real quantile function + kernel noise, clipped to the 1st–99th percentile | smoothed real frequencies | nothing |
| `joint`     | as `marginals` | as `marginals` | Gaussian copula: pairwise dependence, including between numbers and categories, and which values tend to be missing together |

All levels keep missingness rates, decimal places and date formats. Columns
are fitted to compact summaries (a quantile grid of at most 2,001 points, level
counts), never resampled verbatim.

`joint` details: categories are scored at their latent normal's conditional
mean and the correlation is corrected for the resulting shrinkage. Each column
with missing values gets its own indicator dimension. Past 500 columns the
correlation becomes a low-rank factor model (rank `copula_rank`, at most one
factor per 10 fitting rows).

## Differential privacy

For tables, an optional formal guarantee: every column is learned only from
noisy, person-weighted counts, so adding or removing any one person changes
the probability of any puppet by at most a factor e^ε (plus δ).

```sh
sockpuppet make DM.csv --epsilon 3                # person column found: USUBJID
sockpuppet bundle patients.csv encounters.csv claims.csv --epsilon 3
```

In the UI: tick **Differential privacy** under the fidelity slider, pick a
budget and the person column. In a config: `"dp": {"epsilon": 3, "unit":
"USUBJID", "delta": 1e-6, "max_rows_per_unit": 100}`.

- **Person, not row.** With a unit column, each person's rows (at most
  `max_rows_per_unit`, picked at random) weigh 1/their number, so one person
  adds at most 1 to any count whatever number of rows they have. Without one,
  each row is a person.
- **Finding the person.** Left out (or `"auto"`), the unit is the ID column
  whose name says it identifies people (USUBJID, subject_id, PATIENT, donor,
  participant, MRN...); `--unit none` (`"unit": null`) means one row per person.
  In a set of tables, IDs are linked by value as well as by name, so
  `patients.Id`, `encounters.PATIENT` and `claims.PATIENTID` are one person key.
  A table without it but with another key (labs with only `hadm_id`) gets each
  row's person through a table that has both, and shares the person's budget.
  Small codes (1-20) and row counters don't count as links. Tables with no link
  to people (code lists, trial design) are protected per row.
- **Secret noise.** The noise comes from the seed and the local secret key:
  the same seed and key reproduce a puppet, but without the key nobody can
  recompute the noise and subtract it.
- **Accounting.** zCDP with Gaussian noise; ε is split evenly over columns.
  In a bundle, the budget is split over the tables that hold the unit column
  plus one share for the fresh IDs, so ε holds for a person across all files.
  Tables without the unit column (trial design, code lists) get the full budget
  per row. The report's first check states the guarantee; `info.dp` has the
  details.
- **What changes.** Numbers and dates: a noisy power-of-two search for the
  range, then a noisy histogram (`params.dp_bounds: [lo, hi]` skips the
  search). Categories: only labels whose noisy count clears a threshold that a
  single person can't reach are released; the rest are merged into
  `RARE_CATEGORY`. List public labels in `params.dp_labels` to skip that.
  IDs: fresh IDs in common formats; the unit column gets one pool of fresh IDs
  shared by every table, so joins hold. `keep`, `pseudonymize` and
  `generalize` use real values and become `synthesize`, with a warning.
- **Treated as public:** row count, number of people, column names, types and
  formats, missing-value codes. Column names that look like IDs (P001, P002...)
  get a warning: rename them, or turn the table so they become rows.
- **Not supported:** `joint` level and omics matrices.
- **The report under DP.** Its checks measure the puppet as made with the
  table's whole ε (a conservative stand-in in a set of files). A very noisy
  puppet is mostly a few repeated rows; the memorization test then has few
  independent samples, which the report says and accounts for.
- **Cost.** The noise is per person, so small data pays most. On the
  heart-failure test set (299 rows, 13 columns), the distance of numeric
  columns from the real ones is about 4× larger than without DP at ε = 3 and
  17× at ε = 1. Columns with too few people to measure are left empty, and
  rare labels disappear (SDTM `SITEID` at ε = 3). Use ε ≥ 3 for data of a few
  hundred people, give public bounds and labels where you know them, and drop
  columns you don't need: every column shares the same budget.

## Config

`init` writes a JSON file with one entry per column:

```json
{"name": "patient_id", "type": "id", "action": "pseudonymize", "rename_to": null, "params": {}}
```

- **types**: continuous, integer, count, categorical, date, id, text, gene_id, empty
- **actions**:
  - `synthesize`: generate fake values (default for most types)
  - `pseudonymize`: consistent, format-preserving fakes (`PT-00123` → `QX-00948`); default for IDs
  - `generalize`: numeric → quantile bins (`params.n_bins`, default 5, open-ended outer bins); date → year or month (`params.granularity`)
  - `keep`: real values, shuffled independently of other columns (default only for gene IDs)
  - `drop`
- **rename_to**: output column name.
- Global: `fidelity`, `seed`, `n_rows`, `rare_category_threshold` (levels with
  fewer rows are merged into `RARE_CATEGORY`, default 3), `shuffle_real_columns`,
  `fit_rows` (rows sampled to fit the copula, default 100,000), `copula_rank`,
  `matrix` (omics engine settings, see below; null for ordinary tables), `dp`
  (differential privacy, see above; null when off).
- Per-column `params`: `decimals`, `date_format`, `missing_values`,
  `rare_threshold`, `bounds_quantiles`, `n_bins`, `granularity`, `namespace`,
  `dp_bounds`, `dp_labels`.

## Missing-value codes

Many datasets write "missing" as a number: Pima's 0 for an unmeasured insulin,
-9 or 999 in survey data. Sock Puppet detects two kinds automatically:

- **0 as "not measured"**: a pile of zeros cut off from the measurements (the
  smallest positive value is at least 3× the usual spacing between values).
  True zero counts (0, 1, 2…) don't qualify;
- **sentinels**: -1, -9, -99… in an otherwise non-negative column, or 99, 999…
  far above every other value (at least 0.5% of values).

Codes go in `params.missing_values` (`inspect` shows them; edit or empty the
list to override). They are modeled as missing, so they don't distort the real
measurements, and **written back as the same code** in the puppet, so a
pipeline built on it learns to handle them.

## Omics matrices

Expression matrices (genes × samples, or samples × genes) are detected and
handled by a separate engine, configured in the `matrix` section of the
config. The record to protect is the *sample*, and there are few of them next
to thousands of genes, so:

- counts get a **negative binomial per gene** (mean per sample group,
  dispersion shrunk towards the mean–dispersion trend, as in DESeq2/edgeR) and
  log-normal library sizes; normalized values get a normal per gene; fractions
  in 0–1 (methylation beta values) a normal on the logit scale;
- sparse single-cell matrices stay sparse and are drawn in chunks;
- puppet sample *k* stands in for real sample *k*: same group, pseudonymized
  name (so it joins with a pseudonymized metadata table), values from the model;
- gene IDs and annotations (length, chromosome) are kept, in order.

Levels mean something specific here:

| level | gene parameters | when |
|-------|-----------------|------|
| `shape` | fitted, then **shuffled across genes**: realistic distributions, mean–variance trend and group effects, but no gene's values follow the real samples | default under 100 samples |
| `marginals` | gene-specific | 100+ samples, after checking the report |
| `joint` | gene-specific + factor model (rank 2, or `matrix.rank`) | many samples |

Groups (`matrix.groups`: sample → group for genes × samples files, or a
categorical `matrix.group_column`) preserve condition differences. With few
samples per group, gene-specific group means *are* those samples (Homer et
al. 2008); `make` warns, and on GSE60450 (2 replicates per group) memorization
reached 1.00 at `marginals` but stayed at chance at `shape` with the same groups.

## Pseudonyms

Pseudonyms come from format-preserving encryption: a keyed Feistel permutation
(SipHash-2-4 round function) over the letters and digits of each value, with
separators, case and leading zeros kept. Being a permutation, it is:

- **collision-free**: distinct IDs always get distinct fakes;
- **consistent**: the same ID gets the same fake in every table and run, so
  puppets of related tables still join;
- **reversible with the key**: `sockpuppet reveal`. No table of real IDs is
  stored anywhere.

Set `params.namespace` on a column to give it its own, unlinkable pseudonyms.

## The report

`make` prints a traffic-light summary and writes a full HTML report (plus
JSON). Skip it with `--no-report`.

**Privacy.** (Omics matrices: the same test on *samples*, splitting within
groups; see `omics_report.py`.) The config is re-run on half of a sample of real rows. The
resulting puppet is compared with that half (train) and with the other half
(holdout), which it never saw:

- **memorization**: share of puppet rows closer to train than to holdout
  (distance to closest record); 0.5 means no memorization;
- **exact copies** and **copies of unique records** (singling out), against
  the rate at which holdout rows match train rows by chance;
- **attribute inference**, as in Anonymeter: knowing all but one column of a
  person, guess the last from their nearest puppet row. Risk = (success on
  train − success on holdout) / (1 − success on holdout);
- configuration checks: real IDs or values kept verbatim, rare categories
  passed through by keep/pseudonymize.

Anonymeter itself is not a dependency: it pins `numpy<1.27` and `pyarrow<22`.

**Fidelity.** The real data and the puppet are compared per column (KS
distance for numbers, total variation for categories), through a heatmap of
how pairwise associations changed, and through a PCA overlay.

The report summarizes the real data, so it is saved privately with the key and
mappings, never next to the puppet.

## Big tables

Wall-clock time of `sockpuppet make --fidelity joint`, from reading the file to
writing the puppet, measured on a laptop under load:

| table | without report | with report |
|-------|----------------|-------------|
| 200k rows × 20 columns | 5 s | 13 s |
| 2M rows × 20 columns (2M unique IDs) | 35 s | 44 s |
| 120 rows × 20,000 genes | 22 s | 59 s |

How:

- Files are read and written through Arrow's multi-threaded CSV engine, and
  kept as Arrow-backed strings.
- Types are inferred from a 20k-row sample.
- Numeric columns are parsed, fitted and sampled as 2D blocks: one vectorized
  pass for a whole expression matrix. Block size is capped at 20M cells, so
  memory stays bounded for tall tables.
- The copula is fitted on at most `fit_rows` rows and sampled in chunks.
- Pseudonyms are vectorized and multi-threaded: about 1M unique IDs in 3 s.
- The report works on samples (20k rows for the holdout test, 5k for
  fidelity), plus hashing of the full tables for exact-copy counts.

The whole table must fit in memory. As Arrow strings it takes roughly its CSV
size.

## What stays local

`~/.sockpuppet/` (override with `SOCKPUPPET_HOME`), owner-only permissions:

- `secret.key`: the pseudonymization key. Anyone with it can reverse the pseudonyms.
- `runs/<puppet>-<timestamp>/`: `config.json` (the exact run), `mapping.json`
  (renamed and pseudonymized columns, for the future un-puppet step),
  `report.html` and `report.json`.

Never share these with the puppet.

## Privacy caveats

- Pseudonymization alone is not anonymization.
- Without differential privacy, the guarantee is empirical: the report
  measures how close the puppet gets to real rows, it doesn't bound it.
- **Few samples, many features.** Any gene-specific statistic from a handful
  of samples identifies them. The omics engine defaults to `shape` under 100
  samples; above that, check the report's memorization before using
  `marginals` or `joint`. The report's matrix test averages up to 30 splits,
  but those splits reuse the same samples, so its standard error counts at most
  n/4 of them; a high share that small data can't confirm is reported as
  "review", not "low risk".
- Reproducibility needs the same seed, config and secret key.

## Tests

```sh
.venv/bin/pytest
```
