# SDTM phase3 test
Dropped phase3.zip (32 MB: 22 Windows-1252 CSVs + define.xml).
Opened 22 tables, 2,945,870 rows, in 18.2 s.
Left out: define.xml (it isn't a data table (.xml))
Shared IDs: USUBJID in 17 tables (3,060 values)

## Types
- AEDTC: date/synthesize  (AE)
- AEENDTC: date/synthesize  (AE)
- AEENDY: integer/synthesize  (AE)
- AESEQ: integer/synthesize  (AE)
- AESTDTC: date/synthesize  (AE)
- AESTDY: integer/synthesize  (AE)
- CMDTC: date/synthesize  (CM)
- CMENDTC: date/synthesize  (CM)
- CMENDY: integer/synthesize  (CM)
- CMSEQ: integer/synthesize  (CM)
- CMSTDTC: date/synthesize  (CM)
- CMSTDY: integer/synthesize  (CM)
- DMDTC: date/synthesize  (DM)
- DMDY: integer/synthesize  (DM)
- DOMAIN: categorical/synthesize  (AE, CM, DM, DS, EX, LB, MH, QS…)
- DSDTC: date/synthesize  (DS)
- DSSEQ: categorical/synthesize  (DS)
- DSSTDTC: date/synthesize  (DS)
- DSSTDY: integer/synthesize  (DS)
- DTHDTC: date/synthesize  (DM)
- EXENDTC: date/synthesize  (EX)
- EXENDY: integer/synthesize  (EX)
- EXSEQ: categorical/synthesize  (EX)
- EXSTDTC: date/synthesize  (EX)
- EXSTDY: integer/synthesize  (EX)
- IDVAR: categorical/synthesize  (RELREC, SUPPAE, SUPPDS, SUPPLB)
- IDVAR: empty/keep  (SUPPDM)
- IDVARVAL: categorical/synthesize  (SUPPDS)
- IDVARVAL: empty/keep  (SUPPDM)
- IDVARVAL: integer/synthesize  (RELREC, SUPPAE, SUPPLB)
- IETESTCD: id/pseudonymize  (TI)
- LBDTC: date/synthesize  (LB)
- LBDY: integer/synthesize  (LB)
- LBORRES: categorical/synthesize  (LB)
- LBSEQ: integer/synthesize  (LB)
- LBSTRESN: continuous/synthesize  (LB)
- LBTESTCD: categorical/synthesize  (LB)
- MHDTC: date/synthesize  (MH)
- MHDY: integer/synthesize  (MH)
- MHSEQ: integer/synthesize  (MH)
- MHSTDTC: date/synthesize  (MH)
- QNAM: categorical/synthesize  (SUPPAE, SUPPDM, SUPPDS, SUPPLB)
- QSDTC: date/synthesize  (QS)
- QSDY: integer/synthesize  (QS)
- QSORRES: categorical/synthesize  (QS)
- QSSEQ: integer/synthesize  (QS)
- QSSTRESN: continuous/synthesize  (QS)
- QSTESTCD: categorical/synthesize  (QS)
- QVAL: categorical/synthesize  (SUPPAE, SUPPDM, SUPPDS, SUPPLB)
- RELID: id/pseudonymize  (RELREC)
- RFENDTC: date/synthesize  (DM)
- RFICDTC: empty/keep  (DM)
- RFPENDTC: date/synthesize  (DM)
- RFSTDTC: date/synthesize  (DM)
- RFXENDTC: date/synthesize  (DM)
- RFXSTDTC: date/synthesize  (DM)
- SCDTC: date/synthesize  (SC)
- SCDY: integer/synthesize  (SC)
- SCORRES: integer/synthesize  (SC)
- SCSEQ: categorical/synthesize  (SC)
- SCSTRESN: integer/synthesize  (SC)
- SCTESTCD: categorical/synthesize  (SC)
- SEENDTC: date/synthesize  (SE)
- SESEQ: integer/synthesize  (SE)
- SESTDTC: date/synthesize  (SE)
- SITEID: categorical/synthesize  (DM)
- STUDYID: categorical/synthesize  (AE, CM, DM, DS, EX, LB, MH, QS…)
- SUBJID: id/pseudonymize  (DM)
- SVENDTC: date/synthesize  (SV)
- SVSTDTC: date/synthesize  (SV)
- TSSEQ: categorical/synthesize  (TS)
- USUBJID: id/pseudonymize  (AE, CM, DM, DS, EX, LB, MH, QS…)
- VISIT: categorical/synthesize  (CM, DS, EX, LB, MH, QS, SV, VS)
- VISIT: id/pseudonymize  (TV)
- VISITDY: categorical/synthesize  (EX, MH)
- VISITDY: integer/synthesize  (CM, LB, QS, SV, TV, VS)
- VISITNUM: categorical/synthesize  (EX, MH)
- VISITNUM: continuous/synthesize  (DS, LB, QS, SV, TV, VS)
- VISITNUM: integer/synthesize  (CM)
- VSDTC: date/synthesize  (VS)
- VSDY: integer/synthesize  (VS)
- VSORRES: continuous/synthesize  (VS)
- VSSEQ: integer/synthesize  (VS)
- VSSTRESN: continuous/synthesize  (VS)
- VSTESTCD: categorical/synthesize  (VS)

## Puppets
Made 22 puppets in 174 s; peak memory 3,330 MB.

## Checks per domain

| domain | rows real → puppet | level | privacy | USUBJID in DM puppet | real IDs kept | date formats kept | notes |
|---|---|---|---|---|---|---|---|
| AE | 11,910 → 11,910 | marginals | low risk | 2250/2250 | 0 | yes |  |
| CM | 75,100 → 75,100 | marginals | low risk | 2290/2290 | 0 | yes |  |
| DM | 3,060 → 3,060 | marginals | low risk | 3060/3060 | 0 | yes |  |
| DS | 5,960 → 5,960 | marginals | low risk | 3060/3060 | 0 | yes |  |
| EX | 5,910 → 5,910 | marginals | low risk | 2540/2540 | 0 | yes |  |
| LB | 595,800 → 595,800 | marginals | low risk | 2540/2540 | 0 | yes | LBORRES: merged 1838 rare level(s) (fewer than 3 rows each) into RARE_CATEGORY; LBSTRESC: merged 1086 rare level(s) (fewer than 3 rows each) into RARE_CATEGORY |
| MH | 18,180 → 18,180 | marginals | low risk | 2540/2540 | 0 | yes |  |
| QS | 1,217,490 → 1,217,490 | marginals | low risk | 2540/2540 | 0 | yes | QSORRES: merged 327 rare level(s) (fewer than 3 rows each) into RARE_CATEGORY |
| RELREC | 2,340 → 2,340 | marginals | low risk | 950/950 | 0 | – |  |
| SC | 2,540 → 2,540 | marginals | low risk | 2540/2540 | 0 | yes |  |
| SE | 7,520 → 7,520 | marginals | low risk | 3060/3060 | 0 | yes |  |
| SUPPAE | 11,910 → 11,910 | marginals | low risk | 2250/2250 | 0 | – |  |
| SUPPDM | 11,970 → 11,970 | marginals | low risk | 2540/2540 | 0 | – |  |
| SUPPDS | 30 → 30 | marginals | low risk | 30/30 | 0 | – |  |
| SUPPLB | 644,030 → 644,030 | marginals | review | 2540/2540 | 0 | – |  |
| SV | 35,590 → 35,590 | marginals | low risk | 3060/3060 | 0 | yes |  |
| TA | 8 → 8 | marginals | low risk | – | – | – | ARMCD: merged 2 rare level(s) (fewer than 3 rows each) into RARE_CATEGORY; ARM: merged 2 rare level(s) (fewer than 3 rows each) into RARE_CATEGORY |
| TE | 7 → 7 | marginals | low risk | – | – | – | ETCD: merged 7 rare level(s) (fewer than 3 rows each) into RARE_CATEGORY; ELEMENT: merged 7 rare level(s) (fewer than 3 rows each) into RARE_CATEGORY |
| TI | 31 → 31 | marginals | low risk | – | – | – |  |
| TS | 33 → 33 | marginals | low risk | – | – | – | TSSEQ: merged 2 rare level(s) (fewer than 3 rows each) into RARE_CATEGORY; TSPARMCD: merged 23 rare level(s) (fewer than 3 rows each) into RARE_CATEGORY |
| TV | 21 → 21 | marginals | review | – | – | – | TVENRL: merged 3 rare level(s) (fewer than 3 rows each) into RARE_CATEGORY |
| VS | 296,430 → 296,430 | marginals | low risk | 2540/2540 | 0 | yes |  |

## References between tables
- SUPPAE → AE by USUBJID + AESEQ: real 11910/11910, puppet 6407/11910 rows find their parent record
- SUPPDS → DS by USUBJID + DSSEQ: real 30/30, puppet 26/30 rows find their parent record
- SUPPLB → LB by USUBJID + LBSEQ: real 644030/644030, puppet 361535/644030 rows find their parent record
