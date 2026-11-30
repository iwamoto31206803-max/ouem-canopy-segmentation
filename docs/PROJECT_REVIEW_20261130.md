# Project review — 2026-11-30 (D6 research milestone)

Status: review disposition for owner review; research execution completed, not a production or Formal R1 acceptance. The [Charter](PROJECT_CHARTER.md), [Design Principles](DESIGN_PRINCIPLES.md) and [Satlas-first ADR](decisions/ADR_20261101_SATLAS_FIRST.md) retain authority. This review does not change their gates or authorize another execution.

## 1. Mission and design disposition

The goal remains a practical GSI RGB (~0.5–0.6 m/ground pixel) 2D Tree/Canopy probability/mask component. OUEM owns georeferencing, wide-area tiling, polygonization, point-cloud/height integration and downstream 3D, shade/thermal/landscape evaluation. Maintain the Satlas-first official Aerial_SwinB_SI backbone and pretrained FPN with a fresh two-class SEGMENT head, documented CC BY-only OAM-TCD, reproducible approximately 0.50 m research preprocessing and grouped splits. No architectural search, threshold tuning, or extra D6 performance analysis is required at this point. The Charter explicitly anticipates broad eligible CC BY data use after small-scale pipeline checks.

## 2. D6 execution and evidence

D6-A1–A5 established objective research-only automatic QA, deterministic K=1 224px products, guarded publication and immutable Reader. [A5 record](implementation/D6A5_OAM_INVENTORY.md), [PR #119](https://github.com/iwamoto31206803-max/ouem-canopy-segmentation/pull/119). D6-B trainer, portable bundle and relay were merged in [PR #120](https://github.com/iwamoto31206803-max/ouem-canopy-segmentation/pull/120). Actual execution is run `d6-a5-main700-01` at `7202b0d8018a93a5a296030bd355ed580be8968d`, not the earlier proposal pin in the runbook. A5 generation `9571151c0037d2ba7b05c9ad46a860579efa547d62a7248eccac7c96b47faf60`; 175 Train groups/patches, 25 fresh Val, separately fixed historical Val18. Official initializer, FP32 batch1 AdamW lr 1e-4 wd 0.01 seed 0, no scheduler/augmentation. Four 175-update cycles completed across reported sessions A–D; fixed schedule and update records 1–700 match, 3 parent links and saved-state fingerprints checked on CPU, final RUN_COMPLETE. No duplicate/skipped committed updates. No GPU replay or uninterrupted bitwise-equivalence claim.

| Evidence | Disposition |
| --- | --- |
| Ten sealed records (Step0, 4 checkpoints, 4 segment summaries, comparison) | Owner-reported independent Drive API readback 10/10; local audit rechecked independent receipt pins and payloads |
| Durable archive | GEEKOM and HDD each 789 files / 4,809,350,392 bytes incl. inputs and notebooks; 778 sealed files / 4,272,585,404 bytes. Independent HDD readback reported |
| Technical audit | Fixed inputs, 700 updates, 4 checkpoints, 3 restore links, 10 evaluation JSON and 43 final panels PASS on reported local audit |
| Distinct GPU runtimes | Demonstrated on owner-operated evidence (A/B restart and new runtime markers, continuation); D notebook evidence also recovered. Independent provider-side confirmation HOLD; C marker/time and original preflight JSON unavailable. Do not relabel HOLD or demand rerun solely for this missing evidence |
| Runtime resources | Tesla T4, 2,143,289,344 bytes peak reserved; 257.038 s update time, 549.918 s summed segment time (excludes waiting and independent readback) |
| Technical/performance derivatives | Technical audit 6 files / 257,461 bytes and performance 21 files / 5,117,197 bytes each preserved in separate GEEKOM/HDD areas with hashes; resource inventory separately reported |

Sources: [archive](https://github.com/iwamoto31206803-max/ouem-canopy-segmentation/issues/100#issuecomment-7256370152), [technical audit](https://github.com/iwamoto31206803-max/ouem-canopy-segmentation/issues/100#issuecomment-7256531188), [performance](https://github.com/iwamoto31206803-max/ouem-canopy-segmentation/issues/100#issuecomment-7256819554), [preservation and resource inventory](https://github.com/iwamoto31206803-max/ouem-canopy-segmentation/issues/100#issuecomment-7257535952). Reviewer inspected repository documents and reports, not private local bytes or reran tests. No new training or deletion in the review. Keep all four checkpoints, D5 Step280/v5 and evaluation evidence; no automatic cloud pruning.

## 3. Scientific findings and stop rule

| Step | preceding 175 mean Train loss | Fresh Val25 CE / micro IoU / macro IoU | Historical Val18 CE / micro IoU / macro IoU |
| ---: | ---: | --- | --- |
| 0 | — | 0.6958 / 0.3535 / 0.3529 | 0.6988 / 0.1941 / 0.1939 |
| 175 | 0.4337 | 0.6005 / 0.3531 / 0.2731 | 0.3810 / 0.0748 / 0.0939 |
| 350 | 0.3157 | 0.3247 / 0.6459 / 0.5674 | 0.2910 / 0.5905 / 0.4211 |
| 525 | 0.2686 | 0.5066 / 0.5798 / 0.5183 | 0.2571 / 0.5800 / 0.3716 |
| 700 | 0.1976 | 0.3561 / 0.5760 / 0.5049 | 0.1956 / 0.6147 / 0.3888 |

Train loss decreases; both cohorts show increased precision and decreased recall from 350 to 700. Fresh Val25 prediction canopy fraction 33.46% to 22.93%, teacher 35.26%; precision 0.8060 to 0.9275, recall 0.7648 to 0.6031. Historical common defined 15-image macro IoU 0.4491 to 0.3888 despite improving pooled micro IoU and CE. Final panels show interior omissions, missed small positives and some boundary/road FP. Overfitting, data composition, calibration or optimization may contribute; not isolated. D5 CPU fixed Val18 micro IoU 0.615659 versus D6 CUDA Step700 0.614704; same historical RGB/teacher crops verified, data and updates differ and device equivalence unverified. Not a controlled data-effect estimate. No performance threshold in D6, no selected optimal checkpoint or threshold. Owner chose to stop further D6 performance analysis and prioritize data resources.

## 4. Fixed OAM-TCD v1 resource baseline

| Split | Tiles / groups | Used tiles / groups (union of G2, v5, A5) | Remaining tiles / groups |
| --- | --- | --- | --- |
| Official Train fold1–4 -> Train | 3341 / 384 | 239 / 189 | 3102 / 195 |
| Official Train fold0 -> Val | 828 / 102 | 46 / 44 | 782 / 58 |
| Official Test, isolated | 439 / 55 | no training/evaluation use in D6 | protected |
| Total | 4608 / 541 | — | — |

All 4,608 TIFF+PNG pairs located by filename/nonzero size; this is not all-byte QA or external SHA authentication. Test pixels not opened. 5,072 published tiles recorded historically incl. 272 CC BY-NC and 192 CC BY-SA outside the frozen 4,608 CC BY partition; do not admit the other 464. A1 record coverage: Train 210 eligible / 41 HOLD / 3090 no A1 record, Val 39 eligible / 15 HOLD / 1 FAIL / 773 no A1 record. R1b-3 technical results use a separate rule set. No automatic promotion. A5-only outside-generation groups: 35/9 existing eligible evidence, 34/14 documentary candidates, 19/4 missing STAC, 121/50 HOLD (Train/Val, sums 209/77). All-three-line unused group counts are 195/58; only 30/8 of the A5 reserves are also unused across those lines. Clarify denominators in future inventory. Among Train unused tiles, 1314 belong to unused groups and 1788 belong to previously used groups (arithmetic from reported counts). Candidate counts are not admissions. All 175 A5 Train tiles allow multiple legal origins, but no two nonoverlapping 224 windows within their grid dimensions; D5 two-window overlap median IoU 0.590 for 69 pairs. Distinguish source-group diversity, distinct tiles and overlapping crops.

## 5. Remaining scope and proposed next milestone

- Prioritize already cached CC BY Train/Val resources: first verify existing inventory and document the admission bottlenecks, then propose a bounded, scalable source/tile selection and QA campaign. Use additional groups and different tiles within groups before relying on overlapping crops; preserve group/alias, fold, bbox/near-source exclusions and protected fixed Val18, fresh Val25 and official Test. Do not assume every cached tile is eligible. Existing 224px black-support rule and published labels-as-is remain the baseline unless a reviewed policy revision is needed. Use source-balanced sampling, avoid allowing tile-rich groups to dominate. Report yield, reasons and resource budget. No blanket per-image visual gate, nor automatic HOLD clearance.
- Retain model/training baseline for next experiment; decide dataset size, window count, update budget, cadence and fresh vs continuation in a later reviewed proposal. Do not optimize from these validation observations or treat increased data as guaranteed improvement.
- Improve operational evidence in the next approved run: persist preflight/runtime record and owner-observed cold-reset evidence before discarding scratch; preserve independent pins and readbacks. Provider-issued runtime IDs/logs may not be obtainable; retain explicit limits. No separate large infrastructure project or GPU rerun merely to fill the present evidence gap.
- Revisit the Charter's M1 workflow and M2 qualitative GSI check explicitly, without adding Japanese quantitative GT as a prerequisite or postponing practical GSI visual checks indefinitely. Source-domain D6 evidence is not target-domain performance. GT54 remains deferred/unverified. Formal R1 0/150 accepted/HOLD, rights (incl. upstream ImageNet and individual attribution) and commercial/OUEM production approval remain separate and unverified.
- #100 may be considered for closure after the documentation disposition is reviewed and accepted with the independent-runtime HOLD explicitly retained; no further performance analysis or evidence-only retraining required. No new execution, acquisition, paid compute, pruning or next experiment is authorized by this review.
