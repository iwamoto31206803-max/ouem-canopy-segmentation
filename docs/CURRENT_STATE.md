# OUEM Canopy Segmentation — Current State

As of **2026-12-21**, D7-B is closed at Step3296, the Komae/Kunitachi GSI CPU pilot is technically accepted, and OUEM has independently accepted the existing PoC v0.1 Step2472 R3 rasters for limited internal research integration. Segmentation and OUEM 3D research proceed in parallel. See the [D8-A research design](D8_RESEARCH_DESIGN.md) and [Next Roadmap](ROADMAP_NEXT.md). Earlier snapshots preserve the evidence and decisions of their dates.

| Track | Current state |
| --- | --- |
| D7 dataset | A1 reviewed 3,341 cached Train tiles. A2 has 1,648 research-eligible Train patches (227 groups) and 25 reused Fresh Val patches. Historical Val18 stays separate. |
| D7 run | **Administratively stopped at 3296/6592** (two of four cycles, Sessions A–D). Exact historical Colab software recovery failed. The original plan, binding and partial-run evidence stand. Successful FINALIZE is absent. |
| Candidates and preservation | Step2472 had the highest observed micro Tree IoU on both fixed validation cohorts. Step3296 is the last verified point. Preserve all four checkpoints, both archives, and E failure/diagnostic evidence. The [closeout review](PROJECT_REVIEW_20261213.md) records the new spot checks and previously accepted CPU restore evidence. |
| GSI pilot | All 150 windows completed across both sites and three candidates. The output grids, QGIS layers and registered overlays passed the technical checks. Step3296 showed smaller and more fragmented predictions than Step2472 on these scenes. The [GSI pilot record](implementation/GSI_R3_PILOT.md) owns the historical comparison. |
| Internal OUEM handoff | [PoC v0.1](implementation/OUEM_CANOPY_POC_V01.md) pins Step2472 and provides an offline CPU patch interface. After provider-side completion, OUEM R5-E accepted the saved Step2472 rasters as horizontal evidence for same-owner private noncommercial research at the two R3 sites. Keep the version, contract and reference products immutable. Step3296 and D6 Step700 remain research references. See the [OUEM handoff](OUEM_HANDOFF.md). |
| Segmentation research | [D8-A](D8_RESEARCH_DESIGN.md) freezes the matched warm-start LR design. D8-B CPU/synthetic preparation and the D8-C synthetic T4 cold resume were accepted. [D8-D](implementation/D8D_MATCHED_RUN_PREPARATION.md) verified the frozen D7 inputs and prepared one private plan. Drive capacity, staged transfer and a separately approved shared Step 0 remain on HOLD. |
| Formal acceptance | **Formal R1 0/150 HOLD**. Official Test and GT54 protected. Practical GSI accuracy, commercial clearance and production acceptance are unverified. The [Charter](PROJECT_CHARTER.md) governs the M1/M2 boundaries. |

| Closed issue | Disposition |
| --- | --- |
| [#126](https://github.com/iwamoto31206803-max/ouem-canopy-segmentation/issues/126#issuecomment-7670176034) | D7 administratively stopped after two of four cycles. The archive and E evidence are preserved. |
| [#130](https://github.com/iwamoto31206803-max/ouem-canopy-segmentation/issues/130#issuecomment-7670176884) | D7 closeout and project governance updates accepted. |
| [#132](https://github.com/iwamoto31206803-max/ouem-canopy-segmentation/issues/132#issuecomment-7687203842) | GSI pilot technical scope accepted after checkpoint identity reconciliation. |
| [#134](https://github.com/iwamoto31206803-max/ouem-canopy-segmentation/issues/134#issuecomment-7687703684) | Closed on provider-side readiness after PR #135 merged. The later OUEM R5-E saved-raster acceptance was recorded as a [follow-up on the closed issue](https://github.com/iwamoto31206803-max/ouem-canopy-segmentation/issues/134#issuecomment-7693885195). |
| [#140](https://github.com/iwamoto31206803-max/ouem-canopy-segmentation/issues/140#issuecomment-8060934385) | D8-C accepted the two synthetic T4 sessions, cold restore and dual-media evidence. PR #141 merged. |

## Historical checkpoint — 2026-11-30 D6 review

| Track | Result | Boundary |
| --- | --- | --- |
| D6-A | A5 175 Train / 25 fresh Val, K=1, 224px, 600 TIFFs; historical Val18 separate | Research-only objective eligibility, not Formal R1 |
| D6-B | Run `d6-a5-main700-01` at `7202b0d8018a93a5a296030bd355ed580be8968d`, 700 updates, four reported sessions, 3 restore links and 700 fixed update logs audited | Owner-operated distinct GPU sessions demonstrated; independent provider confirmation HOLD; no GPU replay/bitwise-equivalence claim |
| Preservation | Ten sealed records independent Drive readback reported; GEEKOM/HDD each 789 files / 4,809,350,392 bytes verified; technical and performance derivatives separately preserved | No automatic cleanup; retain all boundaries, v5 and Step280 |
| Performance | Fresh Val25 micro IoU 0.6459 at Step350 and 0.5760 at Step700; Historical Val18 Step700 0.6147; increasingly conservative positive predictions | Exploratory, not causal data-effect or Japan accuracy; no additional D6 performance analysis |
| Cached fixed CC BY v1 | 4,608 TIFF/PNG pairs located (Train 3341/384 groups; Val 828/102; isolated Test 439/55); Train 3090 without A1 record | Filename/size inventory only, not all-byte QA/admission; separate 464 other-license tiles out of scope |
| Next | Plan broader eligible cached tile/group use, preserve grouped split and protected evaluation; retain baseline model | No dataset size, update count, new processing or GPU run yet approved |
| Formal acceptance | R1 0/150 HOLD, GT54 deferred/unverified; GSI target-domain, commercial and production suitability unverified | Charter M1/M2 gates unchanged; revisit lightweight real-GSI check |

The original runtime JSON and Session C marker/time were not recovered. A/B owner reports and D notebook evidence support the actual cold-resume demonstration; missing provider-side evidence is explicitly retained as HOLD. Do not require retraining solely for this gap. Next approved run should retain preflight and reset evidence. See the [review](PROJECT_REVIEW_20261130.md) for precise evidence boundaries and references.

## Historical checkpoint — 2026-11-26 D5 Step280 recovered, D6-B preparation

| Track | Latest verified or reported result | Status boundary |
| --- | --- | --- |
| Original v5 exploratory research GPU | `d5-v5-main280-01`, 280 updates, Step280 original checkpoint and runtime receipt pinned; SatlasPretrain `Aerial_SwinB_SI` SwinB + FPN + two-class SEGMENT head | Completed exploratory learning; executed GPU lineage independence remains `UNVERIFIED` |
| Frozen v5 dataset | **Train 70 originals / 139 windows; Val 18 originals / 18 fixed windows**; 88 originals / 157 windows / 471 TIFFs | Research-only freeze; not formal R1 acceptance |
| GEEKOM-A6 CPU restore | Step280/Val1241 pilot PASS followed by full fixed Val18 `--assess --step 280` | CPU FP32, 4 threads; actual 18 windows / **903,168 pixels** |
| Step280 fixed Val18 metrics (new CPU recomputation) | Micro tree IoU **0.615659**; Macro tree IoU **0.406824** (16 defined windows); micro F1 **0.762115**; per-image performance strongly variable | Exploratory reference, not practical or Japanese accuracy |
| Evidence identity and durability | **22 files** (18 five-panel PNG + 4 JSON); independent remote Drive readback **20/20 evidence SHA matches** and original GEEKOM SHA anchors for index/completion match | `D5_B2_STEP280_FIXED_VAL18_LOCAL_EVIDENCE_COMPLETE` + `REMOTE_DRIVE_DURABILITY_CONFIRMED` for this scope only |
| D6 next stage | **D6-B implementation and proposal.** Fixed A5 with 175 Train / 25 fresh Val, historical Val18 held separately | [D6-B segmented training runbook](implementation/D6B_SEGMENTED_TRAINING.md). [Issue #100](https://github.com/iwamoto31206803-max/ouem-canopy-segmentation/issues/100). GPU cold resume remains unverified. |
| Formal R1 and target-domain validity | **Formal R1 0/150 accepted / HOLD**; no Japanese positive-tree fixed Val18; original historical GPU-Val18 outputs/CPU equivalence not available | No formal R1, real-GSI, commercial or OUEM production acceptance |

**Scientific milestone:** the Step280 model produces visually coherent canopy-associated predictions in some source-domain cases; compared with the earlier historical 20-step all-background smoke behavior this is an important qualitative advance. It does **not** establish a quantitative apples-to-apples improvement or a fully trained model. Owner paused detailed Val18 FP/FN causal and threshold analysis until larger diverse data and training are designed.

**Trace and governance:** [merged D5-B2 recovery/archival record](implementation/D5B2B_STEP280_VAL18_RECOVERY_RECORD.md), [PR #98](https://github.com/iwamoto31206803-max/ouem-canopy-segmentation/pull/98), [Issue #95](https://github.com/iwamoto31206803-max/ouem-canopy-segmentation/issues/95), [private evidence folder](https://drive.google.com/drive/folders/1BTf3Oap9OrwtWVwT_DgeHMnTTP3F7QWV), [D6-A/B planning baseline](D6_PREPROCESSING_GPU_OPERATIONS_PLAN.md), [current Roadmap](ROADMAP_NEXT.md). The raw `completion.json` correctly keeps `CLOUD_DURABILITY_UNVERIFIED` from creation time; the later independent remote attestation is separate and does not rewrite it.

**Latest handoff (2026-11-23, after D6-A3-1 merge):** [PR #112](https://github.com/iwamoto31206803-max/ouem-canopy-segmentation/pull/112) merged at `4ca82697631110a3f7b7edd02dcb401671c1965f`, installing a **synthetic-fixture-only** bounded K=1 / 224px source-to-GeoTIFF producer, frozen digest-checked generation and separate D6 research reader. Final Codex-reported GEEKOM tests: targeted **176 PASS / 1 SKIP**, full **750 PASS / 2 SKIP / 0 FAIL**, not independently rerun; hardlink-to-partial-unlink interruption and case-fold collisions now covered synthetically. **No real OAM-TCD output or GPU training.** [Issue #110](https://github.com/iwamoto31206803-max/ouem-canopy-segmentation/issues/110) closed.

**A3-2b update (2026-11-25).** The owner-authorized Windows CPU pilot passed on exactly two new Train and two fresh Val sources. D6Data verified all four 224×224 patches and 12 GeoTIFFs. The CLI took 18.78 s with 766 MiB peak working set and about 0.60 MiB peak observed file allocation. One source had an external expected SHA and three had locally observed SHA only. Fixed Val18 and official Test remain protected. GT54 is deferred with geographic independence unverified. Formal R1 remains HOLD. [Pilot record and batch proposal](implementation/D6A3_BOUNDED_PILOT.md). [Issue #113](https://github.com/iwamoto31206803-max/ouem-canopy-segmentation/issues/113).

**D6-A4 (2026-11-26).** The cached-data campaign froze and verified 80 distinct groups (75 Train, 5 fresh Val), including four reused pilot patches. Three serial shards generated 76 new patches; the unified Reader verified all 240 TIFFs and a CPU source-balanced schedule. Cached documentary evidence and fresh-Val availability limited the cohort below the 200-group target. [D6-A4 result and Reader contract](implementation/D6A4_CACHED_GENERATION.md). [Issue #116](https://github.com/iwamoto31206803-max/ouem-canopy-segmentation/issues/116).

**D6-A5 (2026-11-26).** The reusable inventory covers 541 official catalog groups, with 4,169 cached official Train pairs and STAC evidence for 414 groups. The research generation contains **175 Train and 25 fresh Val**. It references all 80 A4 patches in place and adds 120 patches from groups new to v5. All 600 TIFFs and one complete CPU schedule cycle were verified. [Inventory rebuild and generation record](implementation/D6A5_OAM_INVENTORY.md). [Issue #118](https://github.com/iwamoto31206803-max/ouem-canopy-segmentation/issues/118).

**D6-B preparation (2026-11-26).** The proposed run uses the fixed A5 175 Train / 25 fresh Val and a separate historical Val18, with 700 updates across multiple Notebook sessions. The portable bundle, segmented Trainer and Drive relay procedures are ready for implementation review. The CPU surrogate recovery test and local staging checks cover their respective boundaries. Cloud transfer and GPU execution await a separate decision. [D6-B segmented training runbook](implementation/D6B_SEGMENTED_TRAINING.md). [Issue #100](https://github.com/iwamoto31206803-max/ouem-canopy-segmentation/issues/100).
**Prior handoff (2026-11-21, after D6-A2 closure):** [D6-A2 Issue #106](https://github.com/iwamoto31206803-max/ouem-canopy-segmentation/issues/106) completed; Codex reports same frozen 24-source corpus passed offline QA twice with **20 research-eligible / 4 geometry HOLD** and matching per-source decisions/crop coordinates; no manual visual gate or new training products. First/repeat reported 29.563/28.938 s and 612,687,872/611,504,128 B peak working set. Only four sources had external publisher-linked SHA pins; twenty were locally observed/unverified. The **24-image yield is conditional on the prior 904 metadata/STAC-qualified pool** (official Train catalog 4,169 → STAC 1,166 → documentary qualified 904 → sampled 24). Private receipts were not independently opened in this review. **Next:** [A3-0 reviewed design Issue #108](https://github.com/iwamoto31206803-max/ouem-canopy-segmentation/issues/108) is complete; [A3-1 Issue #110](https://github.com/iwamoto31206803-max/ouem-canopy-segmentation/issues/110) authorizes **synthetic-only CPU** implementation of bounded, idempotent 224px GeoTIFF producer and separate D6 research-only loader. **No real source raster product generation, bulk processing or GPU authorized.**

**Historical handoff (owner clarification 2026-11-21):** proceed with **D6-A**'s [objective auto-QA policy audit](implementation/D6A_OBJECTIVE_QA_POLICY_AUDIT.md) and source-to-patch automation design; prioritize a **machine-explainable source/window admission rule** over demanding bitwise identical results on distinct PCs. **Do not implement D6-B independently now**; return to [Issue #100](https://github.com/iwamoto31206803-max/ouem-canopy-segmentation/issues/100) when preparing the next training experiment to add free-tier GPU session continuity, Google Drive short-term checkpoints, GEEKOM durable recovery and optional paid-compute review. Protect frozen v5 and Step280; no new Train/Val data, thresholds, GPU provider, expenditure or training is authorized by this documentation decision.

## Historical checkpoint — 2026-11-18 Phase C complete

The Phase C1–C8 research-data engineering and the bounded scientific inventory are complete. Issue #81 was independently reviewed PASS for the inventory scope and closed. Targeted human image confirmation and a new v5 GPU experiment remain pending. The local evidence summarized here is **CODEX_LOCAL_REPORT**. The independent review checked the published report, repository and official documentation without independently opening or hashing private pixels. Evidence classes are defined in the [2026-11-18 Project Review](PROJECT_REVIEW_20261118.md). [Scientific review disposition](https://github.com/iwamoto31206803-max/ouem-canopy-segmentation/issues/81#issuecomment-6971582740)

| Track | Current evidence / status |
| --- | --- |
| Historical Satlas GPU execution | G1-B T4 step, G2 Train7 / 20 steps with Step10 continuation and Step20 restore, G3-A Val3 inference demonstrated |
| Useful canopy model quality | **NOT MET**. Historical Step20 argmax predicted all background, Tree IoU/F1 zero |
| Fixed 150-image technical QA | PASS 55 / HOLD 94 / FAIL 1 |
| Formal R1 | **0/150 accepted, all 150 HOLD** |
| Phase B geometry pool | Train 91 / Val 19, totaling 110 potentially placeable original images |
| Research v5 | **Train 70 originals / 139 windows + Val 18 originals / 18 fixed windows**, totaling 88 originals / 157 windows / 471 TIFFs |
| v5 research review | `FROZEN_RESEARCH_CANDIDATE_PENDING_INDEPENDENT_REVIEW`. CLEAR records AI screening, with human image confirmation pending |
| v5 training | **GPU run unperformed**. Existing reader/sampler CPU validation is reported, a v5 CUDA entrypoint remains to be implemented |
| Japan/GSI and commercial use | Suitability **NOT VERIFIED**, commercial/production use unapproved |

### v5 identity and scientific limits

These pins are transcribed from the completed C8/scientific reports. This documentation task performed no fresh local artifact hash validation. Locate the external audit root on GEEKOM and reconcile it before reuse. The reported directory identifier is `phase-c8-expansion-20261116-01/dataset-v5`. [Phase C8 report](https://github.com/iwamoto31206803-max/ouem-canopy-segmentation/issues/80)

| Reference | Reported SHA-256 |
| --- | --- |
| `dataset-v5/crop_plan.json` | `b6711c33eafed51dd8d42040abf13e3a52601d5be54b08479217ac7e043c8692` |
| `research_review.json` | `ccda53e9dac2c40fda6be718b9fc8a57dc35e6210fcc271a5a5533e390456dbc` |
| `dataset_freeze_v5.json` | `d7a72bdf1c792678cee0030c72dded18d3cdd6639a800c12ebafc63ba3fa1978` |
| Complete dataset identity digest | `a645e831c4214cab913506e01fe9160f5272cf8aed1a6b00bbbf35964cd3b6d7` |

- Individual tree and tree-canopy positives are intended to be merged. The reported eight-source RGB-nonzero / Pillow-L-positive comparison differed by zero pixels. Full segment/category correspondence remains unverified and is not a prerequisite for the bounded exploratory experiment. Annotation-quality questions about shrubs, crops and nursery crowns remain for targeted review. [Official-policy clarification](https://github.com/iwamoto31206803-max/ouem-canopy-segmentation/issues/81#issuecomment-6916261686)
- Sixty-nine Train sources have two windows, with median pair IoU 0.590062, 18 pairs above 0.8 and 6 above 0.9. Their union across 139 windows is about 89.68 single-window-area equivalents. This quantity measures geometric area. Statistical effective sample size remains unverified.
- Val18 has 15 positive and 3 all-background windows. Japanese Val461 is a background shoreline window, leaving Japanese positive-tree validation absent. Keep Val18 IDs, locations and products immutable.
- The 110-source pool partitions into 88 research candidates, 16 fully held cases and 6 unexamined sources, IDs 544, 965, 2299, 3062, 3100, 3195. Source614 additionally has one held window. Their processing requires a later scoped decision.
- Source-byte and individual CC BY 4.0/STAC checks are Codex-reported documentary evidence. Physical all-pixel validity, independent human imagery sign-off and final commercial rights remain unresolved. The research route has RGB/fraction/mask products. The [Formal R1a contract](implementation/R1A_DATASET_CONTRACT.md) additionally requires validity fraction and source-bound formal review objects.

These scientific quantities and limitations come from the [Issue #81 report](https://github.com/iwamoto31206803-max/ouem-canopy-segmentation/issues/81#issuecomment-6918370260). Earlier v1–v4 hashes, source lineage, held windows and the G0–G3 experiments remain preserved. The [C4 v1 / Val7 procedure](implementation/PHASE_C4_RESEARCH_DATASET.md) retains its historical scope.

### Historical immediate handoff (superseded on 2026-11-21)

On GEEKOM, perform the read-only local evidence/SHA preflight and human review of the pinned 24 CLEAR + 9 held contact-sheet windows. Prioritize the CLEAR/held nursery and planting-row contrasts, linear teacher edges and known coverage margin. Then prepare a bounded research experiment plan with fixed Val18 and a small reviewed CUDA bridge. Follow the gates in the [current Roadmap](ROADMAP_NEXT.md).

`ResearchData` and `r2_train.make_plan` provide the research input/source-balanced schedule. `r2_train.train` enforces CPU FP32. The historical G2 CUDA entrypoint is fixed to Zenodo10 / 20 steps, and G3-A uses historical Val3. A new v5 GPU integration and its execution remain pending. Confirm CUDA capacity on the chosen T4 or other runtime. GEEKOM's role as the image-review host does not establish CUDA availability.

The source history is [Phase B #68](https://github.com/iwamoto31206803-max/ouem-canopy-segmentation/issues/68), [C4 #75](https://github.com/iwamoto31206803-max/ouem-canopy-segmentation/issues/75), [C5 #77](https://github.com/iwamoto31206803-max/ouem-canopy-segmentation/issues/77), [C6 #78](https://github.com/iwamoto31206803-max/ouem-canopy-segmentation/issues/78), [C7 #79](https://github.com/iwamoto31206803-max/ouem-canopy-segmentation/issues/79), [C8 #80](https://github.com/iwamoto31206803-max/ouem-canopy-segmentation/issues/80), and [scientific review #81](https://github.com/iwamoto31206803-max/ouem-canopy-segmentation/issues/81).

## Historical checkpoint — 2026-11-14

The following checkpoint and the 2026-11-07 sections preserve their dated content. Documentation PRs #41 and #65 were merged. Earlier draft/proposal wording records its decision-stage provenance, while run-specific approvals remain separate.

Original as-of statement was 2026-11-14 policy/status proposal, preserving 2026-11-07 evidence. Original status was Draft for review, with technical pipeline PASS and useful model/M1 completion not yet established.

## 2026-11-14 checkpoint (newer than the 2026-11-07 reference below)

- **Scientific outcome:** The Satlas-first backbone/FPN + two-class SEGMENT route remains preferred. The old T4 20-step training and restore/inference pipeline worked; its three fixed Val crops gave Tree IoU/F1 = 0 with all-background predictions. M1 model quality and GSI suitability remain **NOT MET / NOT VERIFIED**, respectively.
- **Data:** Fixed OAM-TCD candidate pool 150 (Train 120 / Val 30) has Technical PASS **55** (Train 49 / Val 6), HOLD **94**, FAIL **1** (4508 grayscale TIFF). **Formal R1 accepted = 0**; Technical PASS is not training admission. Existing Zenodo10 are smoke-only.
- **Pilot:** Train 717/1054 and Val 1241/461 are fixed for the R1d four-image workflow. PR [#61](https://github.com/iwamoto31206803-max/ouem-canopy-segmentation/pull/61) added bounded synthetic preparation, and PR [#63](https://github.com/iwamoto31206803-max/ouem-canopy-segmentation/pull/63) merged G3/G4 proposals plus evidence-only readiness (main `c8e6eac2a6b6e20dc166c15d8f2e9d4b8573b538`). The four real GeoTIFF sets were **NOT generated**. G3/G4 and human execution approval are **PENDING**, all formal candidates remain HOLD, and the existing real-mode gate is `REAL_EXECUTION_DISABLED`.
- **Sandbox:** User-observed Windows Sandbox feature enabled, disabled-network guest startup succeeded; no guest Python/GDAL/Job/output smoke has been run. Issue [#64](https://github.com/iwamoto31206803-max/ouem-canopy-segmentation/issues/64) remains open but can be **paused**, as an optional environment experiment rather than a prerequisite for ordinary coding, synthetic tests, data planning or Trainer development.
- **Proposed risk-proportionate policy:** [Design Principles](DESIGN_PRINCIPLES.md#risk-proportionate-execution-policy-2026-11-14-proposal) and [Next Roadmap](ROADMAP_NEXT.md#2026-11-14-priority-reset--focus-on-useful-training-not-compulsory-isolation). Focus on data supply, a generalized Trainer and meaningful model assessment. Sandbox and mandatory zero-byte network proofs should not be blanket requirements; any real-data execution route remains subject to a separate explicitly approved, source-bound contract and applicable code-gate changes. No license, G3/G4, `ALL_VALID`, R1 or real execution permission is conferred by this proposed note.

**Historical reference:** Sections 1–6 below retain the 2026-11-07 evidence and pinned artifacts. They are not silently rewritten into the 2026-11-14 execution outcome.

## 1. Active direction

- **Target:** GSI aerial RGB (~0.5–0.6 m/local-ground pixel) to reproducible 2D Tree/Canopy probability and mask; subsequent geospatial/3D/thermal/landscape work belongs to OUEM.
- **Preferred model:** Ai2 SatlasPretrain `Aerial_SwinB_SI` official Swin-B backbone/FPN plus freshly initialized official 2-class SEGMENT head, fine-tuned on license-verified OAM-TCD data.
- **Source generation:** Zenodo `11617167-v1.0.0` is the active source for the existing smoke set; the previous Hugging Face inventory and black-border pilots remain historical evidence. Avoid silently mixing their metadata or license assertions.
- **Current processing:** near-0.50m local-ground scale transformation, aligned RGB/fraction/binary/validity rasters; fixed labels, thresholds and provenance. Do not claim native GSI-equivalent image fidelity.
- **No public release or redistribution of trained model/checkpoint weights is planned**. Internal and potentially commercial inference remain intended uses, subject to a separate final organizational rights review.

## 2. Verified small-run lineage

| Step | Scope and evidence | Status |
| --- | --- | --- |
| Windows CPU model/load/real-data preparation | M1-1 to M1-4B bounded experiments, CPU update and continuation tests | PASS within recorded conditions |
| Data inventory and expansion pilots | M1-5A / M1-5B / M1-5C / M1-5D: 4,608-record inventory, black-border HOLD investigation, canonical Zenodo local-adapter tests and bounded candidate selection | Partly accepted; HOLD samples excluded |
| G0 | Frozen Zenodo10, Train7/Val3, 40 TIFFs + manifest, exact SHA-bound transfer | PASS for smoke only |
| G1-A | Dataset ZIP staging, Drive copy and SHA checks | PASS |
| G1-B | Tesla T4 one-step optimizer execution and state restore | PASS |
| G2 | Train7 bounded 20-step training, Step10 continuation, Step20 checkpoint and restore evidence | PASS for pipeline, not performance |
| G3-A | Two-model same-Val3 GPU evaluation, metrics, PNGs, artifacts backed up and SHA verified | PASS for execution; segmentation quality NOT MET |
| G3-D | Additional raw-probability / rank / calibration diagnostics | DEFERRED |
| GSI qualitative model evaluation | New Satlas fine-tuned model on several real GSI scenes | NOT RUN / NOT ACCEPTED |
| Generic large-data training and OUEM handoff | Variable-size data/Trainer/general inference package | NOT IMPLEMENTED / NOT ACCEPTED |

**Acceptance boundary:** The ten archived G0 sample records are accepted for **smoke testing only** and each records `category_level_per_id_validation=NOT_VERIFIED`. R1 may test these as backward-compatible fixtures, but must make separate, auditable QA dispositions before counting them toward its new training-dataset target.

## 3. Pinned smoke references

| Asset | Identifier |
| --- | --- |
| Zenodo10 dataset ID | `ouem-zenodo10-e3db510b1125931d` |
| Zenodo10 manifest SHA-256 | `c2f4ccd56da8770cd73ef1db299d67d5528dcab8ea0051da1c2d5f8174a850ca` |
| Frozen Zenodo10 transfer ZIP SHA-256 | `db282971016895a23052c3006992d3a06c5008c9d98b4e23e1551c1d16ab8521` |
| Ai2 initial model SHA-256 | `f8abf21cadaab2a71859e9d172bec4e5d6b7cc9710882a2f6a4d8aae826db036` |
| G2 Step20 checkpoint SHA-256 | `47044e414c27718d37ea2d67a89f88cc24e2777757db07cfad2286ead2b9e767` |
| G3-A run ID | `m1-7-g3a-01` |
| G3-A commit | `0d5942bcc86f70c3d62ee01f6ef13ec216fb0116` |

Google Drive record locations (not stored in Git; exact SHA and authorizations must be rechecked before re-use):

- Root: `MyDrive/OUEM_Canopy_Segmentation/`
- Data: `02_datasets/zenodo10_g0/zenodo10-g0.zip`
- Official weights: `01_pretrained/aerial_swinb_si.pth`
- Step20: `03_experiments/m1-7-g2-01/step20/zenodo10_g2_step20.pth`
- G3-A evaluation: `03_experiments/m1-7-g3a-01/` (`metrics.json`, `provenance.json`, `result.json`, `sha256.json`, three `val_*.png`)

**Evidence precision:** G3-A reported `G3A_EVALUATION_AND_COPY_PASS`; the present review verified Drive file presence and receipts, but did not independently rehash the entire >1 GB G2 weight artifact. Distinguish stored run-level hash evidence from review-time byte verification.

## 4. G3-A performance evidence

Same three source-domain Val top-left 224×224 crops: IDs **1972, 269, 3785**, 50,176 pixels each.

| Metric (micro unless noted) | Reconstructed Step0 | G2 Step20 |
| --- | ---: | ---: |
| Tree IoU | 0.342478 | 0 |
| Tree F1 | 0.510218 | 0 |
| Precision | 0.342691 | undefined (no predicted positives) |
| Recall | 0.998187 | 0 |
| Predicted canopy fraction | 0.992679 | 0 |
| Pixel-mean cross-entropy | 0.696020 | 0.611718 |

Step0 Head/Upsample equality with the original training-time initialization is **NOT_VERIFIED**. At Step20, binary prediction is all background; lower CE alone is not an accepted segmentation improvement. Exploratory PNG confidence differences between GT-tree and GT-background are not proof of usable boundaries, nor a basis to optimize a validation threshold. The three crops are **not whole-image validation** and do not establish GSI performance.

## 5. Important open items

- **Data:** first expansion to **~100 R1-accepted images** (provisional 80 Train / 20 Val; archived Zenodo10 images count only after R1 requalification); rights, mask categories, black-border validity, source scene independence and meaningful geographic/tree-cover diversity; no holdout/GT54 leakage.
- **Model:** yet to deliver demonstrably useful canopy masks; loss behavior on larger data, source-domain generalization, and GSI visual suitability unknown.
- **Scaling:** hard-coded Zenodo10 sample/size constraints, 20-step-only Trainer, per-step full dataset validation, fixed Val3 crops, Colab interruption resilience, compute cost.
- **Commercial:** source attribution and Satlas/ImageNet lineage reviewed at an appropriate deployment gate; no current commercial production signoff.
- **OUEM:** fixed inference/tiling/validity/GSD/threshold/geospatial contract and downstream 3D integration not yet accepted.

## 6. Project controls

1. Preserve accepted G0–G3 code, datasets, checkpoints, hash receipts and output directories; do not overwrite for new experiments.
2. New work must use distinct dataset IDs, runs and manifests with reproducible seeds/config; distinguish code tests from real GPU evidence.
3. Keep source `oam_id`/fold grouping and geospatial independence; official OAM holdout and GT54 remain protected.
4. Use [Project Charter](PROJECT_CHARTER.md) for purpose, [Project Review](PROJECT_REVIEW_20261107.md) for the review disposition, and [Roadmap](ROADMAP_NEXT.md) for proposed new phases; all documents remain subject to review until merge.
