# D7-A1 cached Train tile QA

[Issue #122](https://github.com/iwamoto31206803-max/ouem-canopy-segmentation/issues/122) adds a research-only QA campaign for the fixed Zenodo 11617167 v1 catalog. The [D6 project review](../PROJECT_REVIEW_20261130.md), [A5 inventory](D6A5_OAM_INVENTORY.md), and [objective QA policy](D6A_OBJECTIVE_QA_POLICY_AUDIT.md) define the starting evidence. The PR covers implementation and synthetic verification. The real campaign requires the owner's later execution decision.

## Scope and evidence

- The plan accounts for every official Train fold 1–4 tile (3,341 across 384 OAM groups), in ascending numeric image ID order. The 828 fold-0 Val and 439 official Test records contribute metadata to global checks. The existing Fresh Val25 and Historical Val18 stay fixed. GT54 and other-license partitions are outside scope.
- D7 admits different tile IDs in the same exact OAM group, source alias, role and fold. Shared aliases across different groups are held, including when the groups are in different batches. Duplicate IDs are invalid. Catalog envelopes, split/footprint/proximity checks, v5 protected lineage and the tile's declared STAC bbox stay in force. The plan retains tile bounds, group and alias identity, pair presence, STAC pin, region, and A1 history. Metadata and retained-history blockers are reported without opening TIFF/PNG bytes.
- D6-A1 remains the implementation for source and crop tests. The D7 entry point changes candidate identity and accounting. It uses the existing RGB/annotation, hash, label, CRS, grid, declared mask/nodata, and black-source-support checks. The crop remains one deterministic 224×224 window on the approximately 0.50 m area-reduced grid per tile, using the existing 0.5 threshold and no per-image manual decision. White support remains diagnostic. Tile eligibility is exploratory research evidence. Formal R1 and unlisted-source independence remain unchanged/unverified.
- A1 reports are pinned and retained per tile. Previous adverse A1 decisions continue to block. The sole reconsideration reason in this policy is the documented replacement of the D6 candidate-pool duplicate rule for distinct same-group tiles. R1 and Phase C records belong to their original policies. This tool issues no decisions under those policies. Prior successful A1 evidence is retained even when a non-A5 tile is reassessed under the D7 seed.
- A5's manifest and roster pins must agree with the complete 175 Train / 25 Fresh Val generation. Every reused Train crop must match pinned A1 evidence. Reuse rechecks documentary evidence and requires the current TIFF/PNG SHA-256 to match the recorded A5 hashes and any frozen external expected hashes. A mismatch or ordinary tile read error produces a non-eligible result. Resource and contract failures still stop the campaign. Reuse leaves the existing TIFF products and crop unchanged. Observed continuity by itself leaves external authenticity unverified.
- Usage includes both tile and group membership for Zenodo10 (G2), v5 and A5. A group with several eligible tiles contributes one group to the summary. A2 can consume the plan, completed batch results, their plan/receipt SHA and existing full-grid crop geometry, source pins and lineage. A2 still needs its own multi-tile Producer/Reader and source-balanced sampling decision.

## Proposed Windows execution

Use a clean checkout of the reviewed D7 commit, the existing Windows venv, fixed NTFS drives, and a new private directory outside the repository, cache, STAC cache and existing evidence directories. Use the retained A5 files described in the inventory documentation. The inputs config links the reviewed cached catalogs, protected v5 index, A5 manifest/roster, and four A1 reports. The separate inventory is the 541-group 'inventory-current.jsonl', with per-tile membership and STAC pins. Use the accompanying A5 STAC evidence directory already on disk. Keep these inputs read-only.

In PowerShell substitute three private paths and a fresh, already-created output parent. Use the independently retained hashes for the input config and current inventory.

```powershell
$python = ".\.venv\Scripts\python.exe"
$config = "<private A5 controls/inventory-current-inputs.json>"
$inventory = "<private A5 results/inventory-current.jsonl>"
$evidence = "<private A5 STAC evidence directory>"
$private = "<fresh private NTFS output parent>"
$plan = Join-Path $private 'train-tile-plan.json'
$run = Join-Path $private 'train-tile-qa'
& $python -B scripts/d7a1_train_qa.py plan --config $config --config-sha256 224343697bb6ce3b6170156af797c796699489569e91ed9c2a938cb5081f07ea --inventory $inventory --inventory-sha256 5f29e2600154cdf59beac4dc67214972fde618acefa8fdd75b0e1b4fdbcb3dd0 --evidence $evidence --seed 118 --batch-size 300 --output $plan
```

Planning reads metadata, checks pair existence/sizes, binds prior evidence, and streams the COCO file once for the categories of tiles requiring pixel QA. It opens no TIFF/PNG bytes. The output contains all Train tiles, including blocked tiles, and prints its SHA. Retain that SHA with the reviewed plan. Review the count and metadata/current-history blockers before the separately approved pixel run. Set the variable below to the retained plan SHA from this review.

```powershell
$planSha = "<retained reviewed plan SHA-256>"
& $python -B scripts/d7a1_train_qa.py status --plan $plan --plan-sha256 $planSha --output $run
& $python -B scripts/d7a1_train_qa.py run --plan $plan --plan-sha256 $planSha --output $run --batches 1 --execute
& $python -B scripts/d7a1_train_qa.py status --plan $plan --plan-sha256 $planSha --output $run
& $python -B scripts/d7a1_train_qa.py run --plan $plan --plan-sha256 $planSha --output $run --execute
```

The full plan has 12 serial batches at size 300. The first batch is part of the campaign and measures the machine under the same contract. Continue from its boundary if the checks and resource measurements agree with the plan. Use one process per output. Each completed batch has a private 'batch-NNN.json' with exact membership, decisions, report/receipt digest, elapsed time and peak RSS/commit. The sealed report also records the worker's Python, OS, dependency and GDAL versions, the running script hashes, and the plan's launcher-verified Git commit. The offline worker's own Git probe can be unavailable. Resume checks the saved report digest. The campaign records one result for each frozen tile. 'status' reconstructs the aggregate on stdout, reports unfinished tiles as 'NOT_PROCESSED', and keeps that state until every batch is committed. It also reports counts by outcome and reason, reuse versus assessment, group distribution, regional tile counts and source/crop canopy fraction deciles.

The existing Windows Job enforces 2,560 MiB commit, a watchdog stops at 2 GiB observed peak RSS or 3,600 seconds per planning/batch attempt, and startup needs 6 GiB available host RAM. Workers run with existing offline and single-thread environment settings. Plan files are limited to 16 MiB, batch reports to 8 MiB, and the run directory to a 128 MiB logical report budget with space reserved for staging. Keep at least 288 MiB free for the first planning/publication attempt, and preferably 512 MiB for the complete private run. The largest row in the four existing A1 reports was 1,912 bytes, or 573,600 bytes projected for 300 such rows before D7 fields. The cap has headroom beyond that measured record size. Capacity/time and yield on the actual 3,341-tile campaign remain unverified. The resource checks stop the attempt on an overrun. Individual technical failures are retained as tile outcomes.

Restart with the same command, reviewed plan SHA and output after inspecting a stop. The plan pin and full catalog checks apply across all batches. The writer lock is released on process exit. Only a completed, hash-checked receipt advances the prefix. A process kill may leave a private staging directory; it contributes to the storage cap and is not reused. An invalid receipt, gap, unexpected input pin or changed checkout stops the campaign. Preserve prior receipts for review. Public reports should contain counts, timings and non-sensitive hashes only.
