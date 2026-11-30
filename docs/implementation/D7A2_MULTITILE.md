# D7-A2 multi-tile research dataset

[Issue #124](https://github.com/iwamoto31206803-max/ouem-canopy-segmentation/issues/124) defines the implementation and planning scope. Real generation requires a separate approval. The 1,648 eligible Train tiles are fixed by the sealed D7-A1 campaign. The 1,693 HOLD tiles, Historical Val18, official Test pixels and GT54 are outside this dataset. The D6 A5 parent supplies its existing 175 Train and 25 Fresh Val patches, including their exact crop identifiers. The 1,473 new Train tiles each supply one existing A1 224 × 224 crop. The complete dataset is Train 1,648 / Fresh Val 25, with 227 Train source groups. A1 recorded 1,646 observed-only input hash pairs and two external matches. Observed input hashes pin the bytes used by A1. Upstream authenticity, category interpretation, coverage and geographic independence retain the recorded evidence limits. Formal R1 remains HOLD.

## Contracts

- `d7-multitile-roster-v1` pins the 12 sealed A1 batches, campaign plan/status/accounting/checksum index, shared catalog, ordered A5 parent and exact recipes ordered by new `image_id`. Each new recipe includes its A1 receipt/report digest, document evidence, input hash basis, fold, label categories, output grid and crop. The A5 manifest SHA-256 is `66b2ab066eb362c583456bc270609dca533da2bafbf8f9645c07529409e4cff5`.
- `d7-multitile-shard-plan-v1` and `d7-multitile-shard-v1` use existing D6 staging, verified commit, hardlink publication and three GeoTIFF products (`rgb.tif`, `canopy_fraction.tif`, `canopy_mask.tif`). The Producer revalidates source hashes, exact grid, black support and crop, then uses the existing ~0.50 m area reduction and fraction threshold. It retains original labels. There is no crop reselection. One shared catalog check per invocation replaces repeated tile catalog and COCO scans.
- `d7-multitile-dataset-v1` composes the verified D6 parent and ordered D7 shards without copying A5. Every tile, source key and patch ID is unique. A group and metadata alias may recur across parent and shards with the same source identity, role and fold. The final manifest is published only after a complete readback. `D7Data` supplies `samples`, `crop_positions` and `patch(item, split)`. A future portable bundle can supply `resolve(ref, kind)` for `roster`, `aggregate` and `shard` references, including nested A5 references. Keep local manifests and receipts private. At 5,019 TIFFs across the full dataset, the previous 1,536-member and 128 MiB bundle limits need review in D7-B.

## Windows execution after review

Start from the reviewed clean commit and existing Python environment. Use a fresh private control directory and a separate sibling output path on a local fixed NTFS volume. Substitute the sealed D7-A1 campaign directory. Keep the control and product locations outside the repository, source cache, A1 campaign, STAC evidence and the D6 A4/A5 directories. Create the empty control directory yourself if needed. Leave the product path absent for the first run.

```powershell
$py = '.\.venv\Scripts\python.exe'
$campaign = '<sealed D7-A1 campaign directory>'
$controls = '<fresh private control directory>'
$products = '<new private sibling product directory>'
$roster = Join-Path $controls 'roster.json'
& $py -B scripts/d7a2_multitile.py plan --campaign $campaign --output $roster
```

Record and review the displayed `roster_sha256`. Check that the plan reports 30 shards (29 × 50 plus 23). Use the retained reviewed SHA for every production invocation. After explicit generation authorization, run the first shard in the same output directory used for the remaining work.

```powershell
$rosterSha = '<independently retained reviewed roster SHA-256>'
& $py -B scripts/d7a2_multitile.py run --roster $roster --roster-sha256 $rosterSha --output $products --shards 1 --execute
```

Require exit 0 and one sealed result. Check the first shard's `shard-result-001.json` for `manifest_sha256`, elapsed wall time, peak RSS/commit and peak observed allocation. Its manifest must list exactly the first 50 new Train tiles, with verified source commits and all three readback-checked products per tile. If normal, continue using the same roster SHA and output directory.

```powershell
& $py -B scripts/d7a2_multitile.py run --roster $roster --roster-sha256 $rosterSha --output $products --execute
```

Retain the final generation ID and manifest SHA-256 from successful completion. An independent guarded readback can use that retained SHA.

```powershell
$manifestSha = '<retained final manifest SHA-256>'
& $py -B scripts/d7a2_multitile.py verify --manifest (Join-Path $products 'manifest.json') --manifest-sha256 $manifestSha
```

Completed shards keep their recorded manifest SHAs. Existing verified commits allow a partially completed shard to continue without re-encoding those tiles. Stop on changed source or contract bytes, a conflicting or unverified stage, a retained claim or failed readback, missing artifacts, or a resource stop. Preserve the output tree and inspect the recorded state before resuming. A hard kill can leave the underlying D6 claim or an ambiguous shard manifest publication requiring operator reconciliation. Never omit a tile to reach a complete manifest.

## Resource estimate and remaining validation

Run serially using the Windows Job Object and existing offline worker. Limits are 2,560 MiB committed memory, 2 GiB peak RSS, at least 6 GiB available host RAM, 120 seconds per tile, 1,800 seconds per guarded operation, 4 MiB staging per tile and 24 MiB logical / 96 MiB observed allocated bytes per shard. Each 50-tile shard is capped at 254 files. Keep at least 4 GiB free as an operator allowance. The initial check requires 3,136 MiB for all shard caps plus the existing 256 MiB reserve; top-level controls are small but occupy additional space. Approximately 7,500 files are added for the 1,473 new tiles and their receipts, commits and controls.

A5 logged 17,251,248 logical bytes, 18,309,248 observed allocated bytes and 214.84 seconds for 120 new products (120 tiles with three TIFFs each). Linear extrapolation gives about 212 MB logical, 225 MB observed allocated and 44 minutes for new-tile production, plus pin checks, storage scans and aggregate readback. These are planning estimates. The first real shard must measure the actual time, memory and allocation. The reviewed inputs were checked in memory without decoding images; no D7-A2 real output or GPU training was executed.
