# Real-life-size test: a whole SDTM study delivery

A complete clinical-trial delivery, run through the web interface's own API (the same
calls the browser makes when you drop files), at the size a real study team would have.

**Data:** CDISC pilot study CDISCPILOT01 (Alzheimer's, xanomeline vs placebo), SDTM
domains as published by PHUSE in
[phuse-org/phuse-scripts](https://github.com/phuse-org/phuse-scripts/tree/master/data/sdtm/cdiscpilot01)
(MIT licence). The pilot data are de-identified and published for testing and training.

```
.venv/bin/python betatest/sdtm_pilot/run.py download   # 22 .xpt domains + define.xml, define.pdf, blankcrf.pdf, .xsl (157 MB)
.venv/bin/python betatest/sdtm_pilot/run.py delivery   # Part A
.venv/bin/python betatest/sdtm_pilot/run.py phase3     # Part B (builds data/phase3.zip first)
```

`data/` (downloads) and `out/` (puppets, reports) stay local and are git-ignored;
`results/` holds the summaries (`.md` to read, `.json` for the numbers).

## The two parts

| | Part A: `delivery` | Part B: `phase3` |
|---|---|---|
| What is dropped | the delivery folder as-is: 22 SAS transport (`.xpt`) domains, define.xml, 2 PDFs, an XSL stylesheet | one zip: 22 CSVs + define.xml |
| Size | 306 subjects, 294,677 rows | 3,060 subjects, 2,945,870 rows (32 MB zipped) |
| Made how | original files | 10 copies of every subject with new IDs, results jittered ±3%, units `°C`/`°F`, written as **Windows-1252** CSV (how SAS/Excel exports often arrive) |
| Opened | 9 s | 18 s |
| Files left out (with the reason shown) | define.xml, define.pdf, blankcrf.pdf, the .xsl | define.xml |
| Shared ID found | USUBJID in 17 tables | USUBJID in 17 tables |
| 22 puppets made | 59 s, peak memory 1.0 GB | 109–178 s (varies with machine load), peak memory 3.0–3.4 GB |
| Every puppet USUBJID exists in the DM puppet | yes, all 17 tables | yes, all 17 tables |
| Real IDs left in any puppet | 0 | 0 |
| Date columns keep their formats | yes, every domain | yes, every domain |
| Privacy label | low risk, except "review" on DM, SUPPAE, SUPPLB, TV | low risk, except "review" on SUPPLB, TV |

Full per-domain tables: [results/delivery.md](results/delivery.md), [results/phase3.md](results/phase3.md).

## Found and fixed during this test

| # | Problem | Fix |
|---|---|---|
| 1 | A zip of CSVs was rejected; dropping several files failed as a whole if one was unreadable (empty SE, define.xml, a Latin-1 file). | Archives open as a set of tables; unreadable files are left out with a plain reason, and the rest go on. |
| 2 | `'utf-8' codec can't decode byte 0xb0` on Windows-1252 files (the degree sign in units). | Encoding is detected per file: UTF-8 (BOM stripped), else Windows-1252, else Latin-1. |
| 3 | SAS transport and sas7bdat files weren't read. | `.xpt` and `.sas7bdat` are read (puppets are written as CSV, Parquet, etc.). |
| 4 | USUBJID got different fake IDs in each table, so puppets didn't join. | Columns shared across tables and typed as IDs get the same pseudonym in every puppet. |
| 5 | SUBJID and SITEID were typed as numbers. | `…ID` names are IDs (unique) or codes (repeated), with exceptions for words such as LIPID, COVID, ACID. |
| 6 | Partial ISO 8601 dates (`--DTC`: "2003", "2003-05", "2003-05-14", "2003-05-14T09:30") became categories ("RARE_CATEGORY" inside a date column) or invalid pseudonymized dates. | Read as dates; the puppet draws each value's precision with the real frequencies (CMSTDTC year/date/year-month: real 3731/2035/1723, puppet 3786/2005/1700). |
| 7 | VISIT was taken for a key joining 9 tables, because it is unique in the 21-row TV table. | A shared column must be typed as an ID in at least half the tables it joins. |


### Found in the edge-case review afterwards

| # | Problem | Fix |
|---|---|---|
| 8 | Archives were unpacked to a temp folder that was never deleted, and the app's upload folder was only removed on Ctrl+C (not when the terminal was closed or the process killed): copies of real data stayed on disk. | Unpacked folders are removed once loaded; the app cleans up on SIGTERM/SIGHUP too, and removes upload folders of servers that are no longer running when it starts. |
| 9 | Excel "Unicode Text" (UTF-16) files failed. | Detected by their byte-order mark. |
| 10 | European Excel `.csv` with `;` and decimal commas (`70,5;1,80`) was split on commas. | `.csv` delimiters are sniffed too, by which delimiter gives every line the same number of fields. |
| 11 | Partial dates: `keep` turned "2003" into "2003-07-02"; `generalize` to month added a month to "2003"; Excel and Parquet outputs wrote full dates; one value with a time zone or fraction of a second made the column a category; large (chunked) columns crashed the run. | Kept as written; cut, not re-formatted; written as text in every format; time zones and fractions accepted (dropped in the puppet); chunked columns handled. |
| 12 | An ID written `1001.0` in one file and `1001` in another (pandas does this for integer columns with gaps) didn't join. | Whole numbers are compared and pseudonymized in one form. |
| 13 | With only two tables, a column unique in one (VISIT in TV + SV) was still a key. | Half the tables typed as ID is enough only for ID-like names (USUBJID, customer_id). |
| 14 | A table converted to omics kept Marginals even with few samples. | Same rule as an omics file: under 100 samples it starts at Shape. |

## Still open (not changed; need a decision)

- **SUPP-- records lose their parent row.** SUPPAE/SUPPLB point to AE/LB by USUBJID + `--SEQ`;
  `--SEQ` is synthesized per table, so only ~54–56% of puppet SUPP rows find a parent
  (real: 100%). Possible fix: number `--SEQ` 1, 2, 3… within each subject in every
  domain, and draw SUPP `IDVARVAL` from the parent puppet's existing values.
- **Trial-design domains (TA, TE, TI, TS, TV)** describe the protocol, not patients,
  yet their values are synthesized (e.g. arm codes merged into RARE_CATEGORY).
  Keeping them as-is would likely be right for most users.
- **VISITNUM / VISITDY** are typed categorical in some domains and numeric in others.
- **Decimal commas** (`70,5`) are read, but such columns become categories, not numbers:
  values seen 3+ times appear verbatim in the puppet. Reading them as numbers (and writing
  them back with commas) would need a per-column decimal setting.
- **Time zones and fractions of a second** in ISO dates are dropped in the puppet.
- **Start/end date order is lost.** Every real AE ends on or after its start (718/718); in the
  puppet only 49% do at Marginals and 55% at Joint. Possible fix: for `--STDTC`/`--ENDTC`
  pairs, model the duration and add it to the start.
- **Verbatim terms** (AETERM, MHTERM, CMTRT) lose their rare values to RARE_CATEGORY by
  design (≤ 2 rows each could identify a patient); the coded terms (AEDECOD) mostly survive.
