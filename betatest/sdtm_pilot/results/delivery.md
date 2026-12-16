# SDTM delivery test
Dropped the delivery folder (22 .xpt domains + define.xml, 2 PDFs, 1 .xsl).
Opened 22 tables, 294,677 rows, in 9.1 s.
Left out: blankcrf.pdf (it isn't a data table (.pdf)); define-v1-updated-html.xsl (I don't read .xsl files); define.pdf (it isn't a data table (.pdf)); define.xml (it isn't a data table (.xml))
Shared IDs: USUBJID in 17 tables (306 values)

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
Made 22 puppets in 59 s; peak memory 1,000 MB.

## Checks per domain

| domain | rows real → puppet | level | privacy | USUBJID in DM puppet | real IDs kept | date formats kept | notes |
|---|---|---|---|---|---|---|---|
| AE | 1,191 → 1,191 | marginals | low risk | 225/225 | 0 | yes | AESPID: merged 10 rare level(s) (fewer than 3 rows each) into RARE_CATEGORY; AETERM: merged 154 rare level(s) (fewer than 3 rows each) into RARE_CATEGORY |
| CM | 7,510 → 7,510 | marginals | low risk | 229/229 | 0 | yes | CMSPID: merged 2 rare level(s) (fewer than 3 rows each) into RARE_CATEGORY; CMTRT: merged 72 rare level(s) (fewer than 3 rows each) into RARE_CATEGORY |
| DM | 306 → 306 | marginals | review | 306/306 | 0 | yes | SITEID: merged 1 rare level(s) (fewer than 3 rows each) into RARE_CATEGORY; RACE: merged 2 rare level(s) (fewer than 3 rows each) into RARE_CATEGORY |
| DS | 596 → 596 | marginals | low risk | 306/306 | 0 | yes | DSSPID: merged 12 rare level(s) (fewer than 3 rows each) into RARE_CATEGORY; DSTERM: merged 27 rare level(s) (fewer than 3 rows each) into RARE_CATEGORY |
| EX | 591 → 591 | marginals | low risk | 254/254 | 0 | yes |  |
| LB | 59,580 → 59,580 | marginals | low risk | 254/254 | 0 | yes | LBTESTCD: merged 2 rare level(s) (fewer than 3 rows each) into RARE_CATEGORY; LBTEST: merged 2 rare level(s) (fewer than 3 rows each) into RARE_CATEGORY |
| MH | 1,818 → 1,818 | marginals | low risk | 254/254 | 0 | yes | MHSPID: merged 6 rare level(s) (fewer than 3 rows each) into RARE_CATEGORY; MHTERM: merged 829 rare level(s) (fewer than 3 rows each) into RARE_CATEGORY |
| QS | 121,749 → 121,749 | marginals | low risk | 254/254 | 0 | yes | QSORRES: merged 38 rare level(s) (fewer than 3 rows each) into RARE_CATEGORY |
| RELREC | 234 → 234 | marginals | low risk | 95/95 | 0 | – |  |
| SC | 254 → 254 | marginals | low risk | 254/254 | 0 | yes |  |
| SE | 752 → 752 | marginals | low risk | 306/306 | 0 | yes |  |
| SUPPAE | 1,191 → 1,191 | marginals | review | 225/225 | 0 | – |  |
| SUPPDM | 1,197 → 1,197 | marginals | low risk | 254/254 | 0 | – |  |
| SUPPDS | 3 → 3 | marginals | low risk | 3/3 | 0 | – | QVAL: merged 2 rare level(s) (fewer than 3 rows each) into RARE_CATEGORY |
| SUPPLB | 64,403 → 64,403 | marginals | review | 254/254 | 0 | – | QVAL: merged 30 rare level(s) (fewer than 3 rows each) into RARE_CATEGORY |
| SV | 3,559 → 3,559 | marginals | low risk | 306/306 | 0 | yes | VISIT: merged 6 rare level(s) (fewer than 3 rows each) into RARE_CATEGORY |
| TA | 8 → 8 | marginals | low risk | – | – | – | ARMCD: merged 2 rare level(s) (fewer than 3 rows each) into RARE_CATEGORY; ARM: merged 2 rare level(s) (fewer than 3 rows each) into RARE_CATEGORY |
| TE | 7 → 7 | marginals | low risk | – | – | – | ETCD: merged 7 rare level(s) (fewer than 3 rows each) into RARE_CATEGORY; ELEMENT: merged 7 rare level(s) (fewer than 3 rows each) into RARE_CATEGORY |
| TI | 31 → 31 | marginals | low risk | – | – | – |  |
| TS | 33 → 33 | marginals | low risk | – | – | – | TSSEQ: merged 2 rare level(s) (fewer than 3 rows each) into RARE_CATEGORY; TSPARMCD: merged 23 rare level(s) (fewer than 3 rows each) into RARE_CATEGORY |
| TV | 21 → 21 | marginals | review | – | – | – | TVENRL: merged 3 rare level(s) (fewer than 3 rows each) into RARE_CATEGORY |
| VS | 29,643 → 29,643 | marginals | low risk | 254/254 | 0 | yes | VSORRESU: merged 1 rare level(s) (fewer than 3 rows each) into RARE_CATEGORY |

## References between tables
- SUPPAE → AE by USUBJID + AESEQ: real 1191/1191, puppet 629/1191 rows find their parent record
- SUPPDS → DS by USUBJID + DSSEQ: real 3/3, puppet 3/3 rows find their parent record
- SUPPLB → LB by USUBJID + LBSEQ: real 64403/64403, puppet 36137/64403 rows find their parent record
