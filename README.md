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

Formats: CSV, TSV, TXT (delimiter sniffed), optionally gzipped; XLSX; Parquet.
The puppet is written in the format of the output file's extension.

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
  `matrix` (omics engine settings, see below; null for ordinary tables).
- Per-column `params`: `decimals`, `date_format`, `missing_values`,
  `rare_threshold`, `bounds_quantiles`, `n_bins`, `granularity`, `namespace`.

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
  log-normal library sizes; normalized values get a normal per gene;
- puppet sample *k* stands in for real sample *k*: same group, pseudonymized
  name (so it joins with a pseudonymized metadata table), values from the model;
- gene IDs and annotations (length, chromosome) are kept, in order.

Levels mean something specific here:

| level | gene parameters | when |
|-------|-----------------|------|
| `shape` | fitted, then **shuffled across genes**: realistic distributions, mean–variance trend and group effects, but no gene's values follow the real samples | default under 30 samples |
| `marginals` | gene-specific | 30+ samples, after checking the report |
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
- **Few samples, many features.** Any gene-specific statistic from a handful
  of samples identifies them. The omics engine defaults to `shape` under 30
  samples; above that, check the report's memorization before using
  `marginals` or `joint`. The report's matrix test averages up to 30 splits but
  has little power under 20 samples.
- Reproducibility needs the same seed, config and secret key.

## Tests

```sh
.venv/bin/pytest
```
